from transformers import Gemma3ForCausalLM, Gemma3TextConfig
import torch.nn as nn

from Gemma3.Feature_Implanting.Gemma3TextModel_FI import Gemma3TextModel_FI
from Gemma3TextModel_ import Gemma3TextModel_
from Gemma3TextModel__ import Gemma3TextModel__


class Gemma3ForCausalLM_FI(Gemma3ForCausalLM):

    def __init__(self, config: Gemma3TextConfig):
        super().__init__(config)
        self.model = Gemma3TextModel_FI (config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()