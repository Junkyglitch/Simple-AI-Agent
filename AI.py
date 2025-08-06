import random
import time
import torch
import torch.nn as nn 
import torch.nn.functional as F 
from duckduckgo_search import DDGS
import sympy as sp

Actions = ["search_web", "do_math", "generate_response"]

def real_web_search(query):
    with DDGS() as ddgs:
        results = [r for r in ddgs.text(query, max_results=3)]
    return results

def real_calculate(expression):
    try:
        return sp.symplify(expression)
    except:
        return "Calculation Error"

class ActionSelector(nn.Module):
    def __init__ (self, input_size, hidden_size, output_size):
        super(ActionSelector, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=-1)
    
class AIagent:
    def __init__(self):
        self.memory = []
        self.model = ActionSelector(input_size=10, hidden_size=32, output_size=len(Actions))

    def encode_task(self, task):
        vec = [ord(c) % 100 for c in task[:10]]
        while len(vec) < 10:
            vec.append(0)
        return torch.tensor(vec, dtype=torch.float32)
    
    def percieve(self, task):
        self.memory.append(task)
        encoded = self.encode_task(task)
        action_probs = self.model(encoded)
        action_index = torch.argmax(action_probs).item()
        action = Actions[action_index]
        print(f"Action chosen: {action}")
        self.act(action)
    
    def act(self, action):
        if action == "search_web":
            query = self.memory[-1]
            results = real_web_search(query)
            print(f"Top search results: {results}")
        elif action == "do_math":
            expr = ''.join([c for c in self.memory[-1] if c.isdigit() or c in '+-*/'])
            result = real_calculate(expr)
            print(f"Calculation: {result}")
        else:
            print(f"Generating response to: {self.memory[-1]}")
    
    

agent = AIagent()

agent.percieve("Search about AI")
agent.percieve("Calculate 45 * 12")
agent.percieve("Write about creativity")
