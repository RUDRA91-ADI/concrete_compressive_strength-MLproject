import pickle

with open("proccessed_data.pkl", "rb") as file:
    retrieved_data = pickle.load(file)
    print(type(retrieved_data))
    print(len(retrieved_data))
training_X,testing_X,training_Y,testing_Y =(retrieved_data)
print(training_X.shape)
print(testing_X.shape)
print(training_Y.shape)
print(testing_Y.shape)

import torch as t
training_X_tensor=t.tensor(training_X,dtype=t.float32)
print(training_X_tensor.shape)
print(training_X_tensor.dtype)

testing_X_tensor = t.tensor(testing_X,dtype=t.float32)
training_Y_tensor = t.tensor(training_Y.to_numpy(),dtype=t.float32)
testing_Y_tensor = t.tensor(testing_Y.to_numpy(),dtype=t.float32)
print(testing_X_tensor.dtype)
print(training_Y_tensor.dtype)
print(testing_Y_tensor.dtype)

print(training_X_tensor.shape)
print(testing_Y_tensor.shape)

class Concrete_model(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = t.nn.Linear(8,2)
        self.output = t.nn.Linear(2,1)
    def forward(self,x):
        hidden_output=self.hidden(x)
        activate_output=t.relu(hidden_output)
        output_output = self.output(activate_output)
        return output_output
t.manual_seed(42)
model = Concrete_model()
training_Y_tensor=training_Y_tensor.reshape(-1,1)
print(training_Y_tensor.shape)

prediction = model(training_X_tensor)
print(prediction.shape)

# loss functions
loss_function=t.nn.MSELoss()
loss = loss_function(prediction,training_Y_tensor)
print(loss)
print(loss.item())

optimizer = t.optim.SGD(model.parameters(),lr=0.01)


print("Initial loss:", loss.item())

for steps in range(100):
    optimizer.zero_grad()

    prediction = model(training_X_tensor)
    loss = loss_function(prediction, training_Y_tensor)

    loss.backward()
    optimizer.step()

    print("Training step completed")

    prediction = model(training_X_tensor)
    new_loss = loss_function(prediction, training_Y_tensor)

    print("New loss:", new_loss.item())
model.eval()

with t.no_grad():
    test_prediction = model(testing_X_tensor)
    testing_Y_tensor = testing_Y_tensor.reshape(-1,1)

    print(testing_Y_tensor.shape)
    print(test_prediction.shape)

    test_loss = loss_function(test_prediction,testing_Y_tensor)
    print(test_loss.item())
