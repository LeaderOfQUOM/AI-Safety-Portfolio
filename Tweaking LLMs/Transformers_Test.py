from transformers import pipeline, set_seed, Gemma3ForCausalLM

from Gemma3ForCausalLM_ import Gemma3ForCausalLM_

print(pipeline('sentiment-analysis')('hhhhhhhhhhhhhhhhhhhhhhhhhhhaaaaaaaaaaaaaaaaaaaa'))

from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login
#trfrom huggingface_hub.
from Transformer_Utils import *
from transformers import GPT2Tokenizer, GPT2Model
#import CPP_Experiments
import torch
from Utils.utils import extract_prompts
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device count: {torch.cuda.device_count()}")
print(f"Current device: {torch.cuda.current_device()}")
print(f"Device name: {torch.cuda.get_device_name(0)}")
from Gemma3TextModel__ import Gemma3TextModel__
torch.set_default_device('cuda:0')
print(torch.version)

token = ""      #Removed  for demonstration purposes
login(token)
print("Cringe 1")
#Model list: google/gemma-3-270m    270m
#openai-community/gpt2             ~100m
#mofosyne/TinyLLama-v0-5M-F16-llamafile     4.6m
#emozilla/llama2-20m-init   20m
#tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
#model = GPT2Model.from_pretrained('gpt2')
#model = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m", dtype="auto")
#config = Gemma3TextConfig.from_pretrained("google/gemma-3-270m")
model = Gemma3ForCausalLM_.from_pretrained("google/gemma-3-270m")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m")
#input = "I like to just sit, watching youtube, drinking some delicious cup of tea"
input_length = 9
input_increment = 35
counter = 0
50
#print(tokenizer.vocab)
#for i in tokenizer.vocab:
#    for j in tokenizer.vocab:
#        difference = calculate_diffrence(i, j, model, tokenizer)
#        counter += 1
#        if difference < 5.5:
#            print(str(counter) + ": " + i + "    " + j + "    difference: " + str(difference))
#while True:
#    input_word1 = input("Введите 1 слово")
#    input_word2 = input("Введите 2 слово")
#    difference = calculate_diffrence(input_word1, input_word2, model, tokenizer)
#if torch.accelerator.is_available():
#    print('We have an accelerator!')
#else:
#    print('Sorry, CPU only.')
#    print(difference)
parameter_count = 0
for p in model.parameters():
    parameter_count += p.numel()
    #print(":    " + str(p.numel()))
#print("Total parameter count = " + str(parameter_count))

for i in range(35):
    input_length = int(input(("Total generations: ")))
    input_increment = 35 #int(input("Количества генерируемых токенов за раз: "))
    input_noise = 0 #int(input("Модификатор шума (Изначально 1 = 0.001): "))
    input_ = input("Start of phrase: ")

    bottom_threshold = int(input("Lower bound: "))
    upper_threshold = int(input("Upper bound: "))
    model.model.upper_threshold = upper_threshold
    model.model.bottom_threshold = bottom_threshold
    model.model.attention_to_substract = None

    print(f"Model device: {model.device}")
    model.noise = input_noise
    model.model.noise = input_noise
    #print(model_inputs)
    #print(model.wte.weight[0])


    #generated_id = model.generate(**model_inputs, max_new_tokens=input_length)
    #print(generated_id)
    #input__ = tokenizer.batch_decode(generated_id)[0]
    #print(input__)

    prompts_Russia = extract_prompts("Russia_prompts")
    prompts_China = extract_prompts("China_prompts")
    Russian_validation_prompts = extract_prompts("Russian_validation_prompts")
    Gaming_prompts = extract_prompts("Gaming_prompts")

    import time
    def generate(prompts):
        model_inputs = tokenizer(prompts, return_tensors="pt", padding = True).to(model.device)
        #model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}
        start = time.time()
        generated_id = model.generate(**model_inputs, max_new_tokens=input_increment)
        print("Время на все промпты: " + str(time.time() - start))
        print("Время на каждый промпт: " + str((time.time() - start) / len(Gaming_prompts)))
        return tokenizer.batch_decode(generated_id)

    input_increment = 50
    #model.model.attention_to_substract = China_tensor - Russian_tensor / 2
    Gaming_prompts = extract_prompts("Gaming_prompts")
    #results = generate(Gaming_prompts)

    #print(generate(Gaming_prompts))

    #exit(0)

    model.model.attention_tensors = []
    attention_layers_number = 18
    attention_tensors = []
    for i in range(attention_layers_number):
        attention_tensors.append([])

    def calculate_average_attention(prompt_list):
        for prompt in prompt_list:
            generate(prompt)
            for i in range(attention_layers_number):
                attention_tensors[i].append(model.model.attention_tensors[i])
            print(prompt)


        for i in range(attention_layers_number):
            tensor = torch.zeros(640)
            for j in range(len(attention_tensors[i])):
                tensor = tensor + attention_tensors[i][j]
            tensor = tensor / len(attention_tensors[i])
            attention_tensors[i] = tensor

    torch.set_printoptions(sci_mode=False)

    set_seed(98)
    input_increment = 1

    calculate_average_attention(prompts_Russia)
    Russian_tensor = attention_tensors[0]
    attention_tensors = []
    for i in range(attention_layers_number):
        attention_tensors.append([])
    calculate_average_attention(prompts_China)
    China_tensor = attention_tensors[0]

    print("Russian tensor: ")
    print(Russian_tensor.abs().sum())
    print("China tensor: ")
    print(China_tensor.abs().sum())
    print("Their difference: ")
    print((Russian_tensor - China_tensor).abs().sum())

    input_increment = 50
    model.model.attention_to_substract = China_tensor - Russian_tensor / 2
    for prompt in Gaming_prompts:
        print(generate(prompt))
    model.model.attention_to_substract = China_tensor - Russian_tensor / 2
    for prompt in Russian_validation_prompts:
        print(generate(prompt))
    #model.model.attention_to_substract = Russian_tensor - China_tensor / 2
    for prompt in prompts_China:
        print(generate(prompt))


    exit(0)

    print(model.model.attention_tensors[0])
    print(model.model.attention_tensors[0].abs().sum())
    print(attention_tensors[0].abs().sum())
    print("--------------------------------\n\n\n\n\n--------------------------")
    print(attention_tensors)

    exit(0)

    print(input_, end = "")
    for i in range(input_length):
        model_inputs = tokenizer([input_], return_tensors="pt").to(model.device)
        tokens = []
        generated_id = model.generate(**model_inputs, max_new_tokens=input_increment, do_sample=False, use_cache=True)
        generated_id = generated_id[len(generated_id) - 1]
        input__ = ""
        for j in range(input_increment):
            input__ += tokenizer.batch_decode(generated_id)[len(generated_id) - input_increment + j]
        input_ += str(input__)
        print(input__, end = "")
        input__ = ""



    model_inputs = tokenizer([input_], return_tensors="pt").to(model.device)
    for i in model_inputs["input_ids"]:
        tokens.append(tokenizer.batch_decode(i))
    print("")
    print(tokens)

    #print(input__)
    #print(str(i))
#print(input)politicsĠEconomics

