import glob
import os


import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from circuit_tracer.transcoder.activation_functions import JumpReLU
from circuit_tracer.utils import get_default_device


class CrossLayerTranscoder(torch.nn.Module):
    def __init__(
        self,
        n_layers: int,
        d_transcoder: int,
        d_model: int,
        activation_function: str = "jump_relu",
        feature_input_hook: str = "hook_resid_mid",
        feature_output_hook: str = "hook_mlp_out",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        if device is None:
            device = get_default_device()

        self.n_layers = n_layers
        self.d_transcoder = d_transcoder
        self.d_model = d_model

        self.feature_input_hook = feature_input_hook
        self.feature_output_hook = feature_output_hook
        self.skip_connection = False

        self.activation = activation_function
        if activation_function == "jump_relu":
            self.threshold = torch.nn.Parameter(
                torch.zeros(n_layers, d_transcoder, device=device, dtype=dtype)
            )
        elif activation_function == "relu":
            self.activation_function = F.relu
        else:
            raise ValueError(f"Invalid activation function: {activation_function}")
        
        self.W_enc = torch.nn.Parameter(
            torch.zeros(n_layers, d_model, d_transcoder, device=device, dtype=dtype)
        )

        self.b_dec = torch.nn.Parameter(torch.zeros(n_layers, d_model, device=device, dtype=dtype))
        self.b_enc = torch.nn.Parameter(
            torch.zeros(n_layers, d_transcoder, device=device, dtype=dtype)
        )

        self.W_dec = torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    torch.zeros(n_layers - i, d_transcoder, d_model, device=device, dtype=dtype)
                )
                for i in range(n_layers)
            ]
        )
        self.init_parameters()

    @torch.no_grad()
    def init_parameters(self):
        for i in range(self.n_layers):
            torch.nn.init.kaiming_uniform_(self.W_enc[i])

    @property
    def device(self):
        """Get the device of the module's parameters."""
        return self.b_enc.device

    @property
    def dtype(self):
        """Get the dtype of the module's parameters."""
        return self.b_enc.dtype

    def apply_activation_function(self, layer_id, features):
        if self.activation == 'jump_relu':
            mask = features > self.threshold[layer_id]
            features = features * mask
        else:
            features = self.activation_function(features)
        return features

    def encode(self, x):
        W_enc = self._get_encoder_weights()
        features = torch.einsum("bld,ldf->blf", x, W_enc) + self.b_enc[None]
        if self.activation == 'jump_relu':
            post_relu = F.relu(features)
            hidden = post_relu * (post_relu > self.threshold).to(post_relu.dtype)
        else:
            hidden = self.activation_function(F.relu(features))
        return features, hidden

    def decode(self, features):
        recon = torch.zeros(
            features.shape[0], self.n_layers, self.d_model, device=self.device, dtype=self.dtype
        )
        for i in range(self.n_layers):
            layer_features = features[:, i, :]
            recon[:, i:, :] += torch.einsum("bf,lfd->bld", layer_features, self.W_dec[i])
        
        recon += self.b_dec[None]
        return recon
    
    def decode_layer(self, features, layer_id):
        recon = torch.zeros(
            self.n_layers, features.shape[0], self.d_model, device=self.device, dtype=self.dtype
        )
        recon[layer_id:, :, :] += torch.einsum("bf,fld->lbd", features, self.W_dec[layer_id])
        
        if layer_id == 0:
            recon += self.b_dec[:, None, :]
        return recon

    def _decode(self, features):
        recon = torch.zeros(
            self.n_layers, features.shape[1], self.d_model, device=self.device, dtype=self.dtype
        )
        for i in range(self.n_layers):
            layer_features = features[i, :, :]
            recon[i:, :, :] += torch.einsum("bf,fld->lbd", layer_features, self.W_dec[i])
        
        recon += self.b_dec[:, None, :]
        return recon
    
    def forward(self, x):
        _, features = self.encode(x)
        return self.decode(features)

    def _get_encoder_weights(self, layer_id=None):
        """Get encoder weights, loading from disk if lazy."""
        return self.W_enc if layer_id is None else self.W_enc[layer_id]

    def encode_layer(self, x, layer_id, apply_activation_function=True):
        W_enc_layer = self._get_encoder_weights(layer_id)
        features = torch.einsum("...d,fd->...f", x, W_enc_layer) + self.b_enc[layer_id]
        if not apply_activation_function:
            return features

        return self.apply_activation_function(layer_id, features)

    def encode_layer_(self, x, layer_id):
        W_enc_layer = self._get_encoder_weights(layer_id)
        features = torch.einsum("...d,df->...f", x, W_enc_layer) + self.b_enc[layer_id]
        return self.apply_activation_function(layer_id, features)

    def encode_sparse(self, x):
        """Encode input to sparse activations, processing one layer at a time for memory efficiency.

        This method processes layers sequentially and converts to sparse format immediately
        to minimize peak memory usage, especially beneficial for large cross-layer transcoders.

        Args:
            x: Input tensor of shape (n_layers, n_pos, d_model)

        Returns:
            sparse_features: Sparse tensor of shape (n_layers, n_pos, d_transcoder)
            active_encoders: Encoder vectors for active features only
        """
        sparse_layers = []
        encoder_vectors = []

        for layer_id in range(self.n_layers):
            W_enc_layer = self._get_encoder_weights(layer_id)
            layer_features = (
                torch.einsum("bd,fd->bf", x[layer_id], W_enc_layer) + self.b_enc[layer_id]
            )

            if self.activation == 'jump_relu':
                post_relu = F.relu(layer_features)
                layer_features = post_relu * (post_relu > self.threshold[layer_id]).to(post_relu.dtype)
            else:
                layer_features = self.activation_function(F.relu(layer_features))

            sparse_layer = layer_features.to_sparse()
            sparse_layers.append(sparse_layer)

            _, feat_idx = sparse_layer.indices()
            encoder_vectors.append(W_enc_layer[feat_idx])

        sparse_features = torch.stack(sparse_layers).coalesce()
        active_encoders = torch.cat(encoder_vectors, dim=0)
        return sparse_features, active_encoders

    def _get_decoder_vectors(self, layer_id, feat_ids=None):
        to_read = feat_ids if feat_ids is not None else np.s_[:]

        assert self.W_dec is not None, "Decoder weights are not set"
        return self.W_dec[layer_id][to_read].to(self.dtype)

    def select_decoder_vectors(self, features):
        if not features.is_sparse:
            features = features.to_sparse()
        layer_idx, pos_idx, feat_idx = features.indices()
        activations = features.values()
        n_layers = features.shape[0]
        device = features.device

        pos_ids = []
        layer_ids = []
        feat_ids = []

        decoder_vectors = []
        encoder_mapping = []
        st = 0

        for layer_id in range(n_layers):
            current_layer = layer_idx == layer_id
            if not current_layer.any():
                continue

            current_layer_features = feat_idx[current_layer]
            unique_feats, inv = current_layer_features.unique(return_inverse=True)

            unique_decoders = self._get_decoder_vectors(layer_id, unique_feats.cpu())
            scaled_decoders = unique_decoders[inv] * activations[current_layer, None, None]
            decoder_vectors.append(scaled_decoders.reshape(-1, self.d_model))

            n_output_layers = self.n_layers - layer_id
            pos_ids.append(pos_idx[current_layer].repeat_interleave(n_output_layers))
            feat_ids.append(current_layer_features.repeat_interleave(n_output_layers))
            layer_ids.append(
                torch.arange(layer_id, self.n_layers, device=device).repeat(
                    len(current_layer_features)
                )
            )

            source_ids = torch.arange(len(current_layer_features), device=device) + st
            st += len(current_layer_features)
            encoder_mapping.append(torch.repeat_interleave(source_ids, n_output_layers))

        pos_ids = torch.cat(pos_ids, dim=0)
        layer_ids = torch.cat(layer_ids, dim=0)
        feat_ids = torch.cat(feat_ids, dim=0)
        decoder_vectors = torch.cat(decoder_vectors, dim=0)
        encoder_mapping = torch.cat(encoder_mapping, dim=0)

        return pos_ids, layer_ids, feat_ids, decoder_vectors, encoder_mapping

    def compute_reconstruction(self, pos_ids, layer_ids, decoder_vectors):
        n_pos = pos_ids.max() + 1
        flat_idx = layer_ids * n_pos + pos_ids
        recon = torch.zeros(
            n_pos * self.n_layers,
            self.d_model,
            device=decoder_vectors.device,
            dtype=decoder_vectors.dtype,
        ).index_add_(0, flat_idx, decoder_vectors)
        return recon.reshape(self.n_layers, n_pos, self.d_model) + self.b_dec[:, None]

    def compute_attribution_components(self, inputs):
        """Extract active features and their encoder/decoder vectors for attribution.

        Args:
            inputs: Input tensor to encode

        Returns:
            Dict containing all components needed for AttributionContext:
                - activation_matrix: Sparse activation matrix
                - reconstruction: Reconstructed outputs
                - encoder_vecs: Concatenated encoder vectors for active features
                - decoder_vecs: Concatenated decoder vectors (scaled by activations)
                - encoder_to_decoder_map: Mapping from encoder to decoder indices
        """
        features, encoder_vectors = self.encode_sparse(inputs)
        pos_ids, layer_ids, feat_ids, decoder_vectors, encoder_to_decoder_map = (
            self.select_decoder_vectors(features)
        )
        reconstruction = self.compute_reconstruction(pos_ids, layer_ids, decoder_vectors)

        return {
            "activation_matrix": features,
            "reconstruction": reconstruction,
            "encoder_vecs": encoder_vectors,
            "decoder_vecs": decoder_vectors,
            "encoder_to_decoder_map": encoder_to_decoder_map,
            "decoder_locations": torch.stack((layer_ids, pos_ids)),
        }


