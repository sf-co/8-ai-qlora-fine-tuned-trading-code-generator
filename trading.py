# %% [markdown]
# ## First step - generate training data from examples
# 
# There are 3 sample python files generated (via multiple queries) by GPT-4o, Claude 3 Opus and Gemini 1.5 Pro.  
# 
# This notebook creates training data from these files, then converts to the HuggingFace format and uploads to the hub.
# 
# Afterwards, we will move to Google Colab to fine-tune.

# %%
import os
import glob
import matplotlib.pyplot as plt
import random
from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import login
import transformers
from transformers import AutoTokenizer

# %%
# Load environment variables in a file called .env
from datasets import load_dataset, Dataset
load_dotenv()
hf_token = os.getenv('HF_TOKEN')
if hf_token and hf_token.startswith("hf_") and len(hf_token)>5:
    print("HuggingFace Token looks good so far")
else:
    print("Potential problem with HuggingFace token - please check your .env file, and see the Troubleshooting notebook for more")

# %%
# Constants

DATASET_NAME = "trade_code_data"
BASE_MODEL = "Qwen/CodeQwen1.5-7B"

# %%
# A utility method to convert the text contents of a file into a list of methods

def extract_method_bodies(text):
    chunks = text.split('def trade')[1:]
    results = []
    for chunk in chunks:
        lines = chunk.split('\n')[1:]
        body = '\n'.join(line for line in lines if line!='\n')
        results.append(body)
    return results          

# %%
# Read all .py files and convert into training data

bodies = []
for filename in glob.glob("*.py"):
    with open(filename, 'r', encoding='utf-8') as file:
        content = file.read()
        extracted = extract_method_bodies(content)
        bodies += extracted

print(f"Extracted {len(bodies)} trade method bodies")

# %%
# Let's look at one

print(random.choice(bodies))

# %%
# To visualize the lines of code in each 

# %matplotlib inline
fig, ax = plt.subplots(1, 1)
lengths = [len(body.split('\n')) for body in bodies]
ax.set_xlabel('Lines of code')
ax.set_ylabel('Count of training samples');
_ = ax.hist(lengths, rwidth=0.7, color="green", bins=range(0, max(lengths)))

# %%
# Add the prompt to the start of every training example

prompt = """
# tickers is a list of stock tickers
import tickers

# prices is a dict; the key is a ticker and the value is a list of historic prices, today first
import prices

# Trade represents a decision to buy or sell a quantity of a ticker
import Trade

import random
import numpy as np

def trade():
"""

data = [prompt + body for body in bodies]
print(random.choice(data))

# %%
# Distribution of tokens in our dataset

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenized_data = [tokenizer.encode(each) for each in data]
token_counts = [len(tokens) for tokens in tokenized_data]

# %matplotlib inline
fig, ax = plt.subplots(1, 1)
ax.set_xlabel('Number of tokens')
ax.set_ylabel('Count of training samples');
_ = ax.hist(token_counts, rwidth=0.7, color="purple", bins=range(0, max(token_counts), 20))

# %% [markdown]
# # Enforcing a maximum token length
# 
# We need to specify a maximum number of tokens when we fine-tune.
# 
# Let's pick a cut-off, and only keep training data points that fit within this number of tokens,

# %%
CUTOFF = 320
truncated = len([tokens for tokens in tokenized_data if len(tokens) > CUTOFF])
percentage = truncated/len(tokenized_data)*100
print(f"With cutoff at {CUTOFF}, we truncate {truncated} datapoints which is {percentage:.1f}% of the dataset")

# %%
# Let's only keep datapoints that wouldn't get truncated

filtered_data = [datapoint for datapoint in data if len(tokenizer.encode(datapoint))<=CUTOFF]
print(f"After e now have {len(filtered_data)} datapoints")

# %%
# Mix up the data

random.seed(42)
random.shuffle(filtered_data)

# %%
# I don't make a Training / Test split - if we had more training data, we would!

dataset = Dataset.from_dict({'text':filtered_data})

# %%
login(hf_token)

# %%
# Push your dataset to your hub
# I've also pushed the data to my account and made it public, which you can use from the colab below

dataset.push_to_hub(DATASET_NAME, private=True)

# %%



