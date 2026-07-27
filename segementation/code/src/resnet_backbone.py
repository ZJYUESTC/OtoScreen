import os

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


def resnet50(pretrain_backbone: bool = False, **kwargs) -> nn.Module:
    """
    ResNet-50 model with an option to load pretrained weights.

    Args:
        pretrain_backbone (bool): Whether to load pretrained weights for the backbone.
    """
    # Initialize the ResNet model without pretrained weights
    model = models.resnet50(pretrained=False, **kwargs)

    # Load pretrained weights if specified
    if pretrain_backbone:
        try:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate_paths = [
                os.path.join(repo_root, "deeplabv3_resnet50_coco.pth"),
                os.path.join(os.getcwd(), "deeplabv3_resnet50_coco.pth"),
                'D:\\25DCdata\\segementation\\deeplab_v3\\deeplabv3_resnet50_coco.pth',
            ]
            weights_path = next((path for path in candidate_paths if os.path.exists(path)), None)
            if weights_path is None:
                raise FileNotFoundError(
                    "Could not find deeplabv3_resnet50_coco.pth in the repository or current working directory."
                )

            print(f"Loading pretrained ResNet50 backbone weights from: {weights_path}")
            weights = torch.load(weights_path, map_location='cpu')

            # Case 1: the checkpoint is a state-dictionary mapping.
            if isinstance(weights, dict):
                # Collect only compatible backbone parameters under local key names.
                converted_weights = {}

                for key, value in weights.items():
                    # Keep only parameters belonging to the backbone.
                    if key.startswith('backbone.'):
                        # Remove the checkpoint's backbone prefix.
                        new_key = key.replace('backbone.', '')

                        # Verify that the parameter exists in the local model.
                        if new_key in model.state_dict():
                            # Verify that tensor shapes are compatible.
                            if model.state_dict()[new_key].shape == value.shape:
                                converted_weights[new_key] = value
                            else:
                                print(
                                    f"Shape mismatch for {new_key}: model shape {model.state_dict()[new_key].shape}, weight shape {value.shape}")
                        else:
                            # Unmatched parameters are intentionally skipped.
                            pass

                # Load the compatible converted weights.
                missing_keys, unexpected_keys = model.load_state_dict(converted_weights, strict=False)

                print(f"Successfully loaded {len(converted_weights)} parameters from pretrained backbone")
                if missing_keys:
                    print(f"Missing keys (randomly initialized): {missing_keys}")
                if unexpected_keys:
                    print(f"Unexpected keys (ignored): {unexpected_keys}")

            # Case 2: the checkpoint is an nn.Module instance.
            elif isinstance(weights, nn.Module):
                # Extract and load its state dictionary.
                model.load_state_dict(weights.state_dict(), strict=False)
                print("Loaded weights from nn.Module")

            else:
                print(f"Unknown weight type: {type(weights)}")

        except Exception as e:
            print(f"Error loading pretrained weights: {e}")
            print("Continuing with randomly initialized backbone")

    return model


def resnet101(pretrain_backbone: bool = False, **kwargs) -> nn.Module:
    """
    ResNet-101 model with an option to load pretrained weights.
    """
    model = models.resnet101(pretrained=False, **kwargs)

    if pretrain_backbone:
        # Load pretrained weights if specified
        weights = torch.load('path_to_pretrained_weights.pth', map_location='cpu')
        model.load_state_dict(weights)

    return model
