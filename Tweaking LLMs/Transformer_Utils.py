from transformers import pipeline
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login

def calculate_diffrence(word1, word2, model, tokenizer):
    model_input1 = tokenizer(word1, return_tensors="pt").to(model.device)
    model_input2 = tokenizer(word2, return_tensors="pt").to(model.device)
    #word_embedding_vector1 = model.model.embed_tokens.weight[model_input1[0].ids[1]]
    #word_embedding_vector2 = model.model.embed_tokens.weight[model_input2[0].ids[1]]
    word_embedding_vector1 = model.transformer.wte.weight[model_input1[0].ids[0]]
    word_embedding_vector2 = model.transformer.wte.weight[model_input2[0].ids[0]]
    difference = word_embedding_vector1 - word_embedding_vector2
    return difference.norm(dim=0, p=2)