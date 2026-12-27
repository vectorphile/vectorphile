"""peft.utils on vectorphile."""
from vectorphile.peft.hf import (TRANSFORMERS_MODELS_TO_IA3_FEEDFORWARD_MODULES_MAPPING, TRANSFORMERS_MODELS_TO_IA3_TARGET_MODULES_MAPPING,  # noqa: F401
                                 TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING, PeftType, TaskType, get_peft_model_state_dict,
                                 prepare_model_for_kbit_training, set_peft_model_state_dict)
from . import other  # noqa: F401
