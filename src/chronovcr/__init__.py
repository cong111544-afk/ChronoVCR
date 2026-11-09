"""Public API for ChronoVCR."""

from .model import RigidTransformation2D, RigidTransformation3D, TCDynamicModel
from .preprocessing import (
    inverse_gene_pca,
    inverse_spatial,
    inverse_time,
    prepare_tc_inputs,
)
from .regularizers import (
    block_isolated_spatial_loss,
    material_acceleration_loss,
    trajectory_consistency_loss,
)
from .paths import data_root, repository_root, run_root
from .training import TCConfig, train_tc_stvcr

ChronoVCRConfig = TCConfig
ChronoVCRModel = TCDynamicModel
train_chronovcr = train_tc_stvcr

__version__ = "0.2.0"

__all__ = [
    "ChronoVCRConfig",
    "ChronoVCRModel",
    "train_chronovcr",
    "TCConfig",
    "TCDynamicModel",
    "train_tc_stvcr",
    "RigidTransformation2D",
    "RigidTransformation3D",
    "prepare_tc_inputs",
    "inverse_gene_pca",
    "inverse_spatial",
    "inverse_time",
    "trajectory_consistency_loss",
    "material_acceleration_loss",
    "block_isolated_spatial_loss",
    "repository_root",
    "data_root",
    "run_root",
]
