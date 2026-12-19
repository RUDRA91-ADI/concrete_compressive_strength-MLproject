# Concrete Compressive Strength Prediction

A machine learning project built with **Python and PyTorch** to predict the compressive strength of concrete from its mixture ingredients and curing age.

The project uses the **Concrete Compressive Strength** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).

## Project Overview

Concrete strength is influenced by the proportions of its ingredients and the amount of time it has been allowed to cure. This project explores the relationship between those input variables and concrete compressive strength, then trains a neural network to estimate the strength.

- **Dataset observations:** 1,030
- **Input features:** 8
- **Prediction target:** Concrete compressive strength (MPa)
- **Framework:** PyTorch

## Dataset Features

The dataset contains the following eight input features:

| Feature | Description |
|---|---|
| Cement | Cement quantity |
| Blast Furnace Slag | Blast furnace slag quantity |
| Fly Ash | Fly ash quantity |
| Water | Water quantity |
| Superplasticizer | Superplasticizer quantity |
| Coarse Aggregate | Coarse aggregate quantity |
| Fine Aggregate | Fine aggregate quantity |
| Age | Curing age in days |

The target column is **Concrete compressive strength (MPa)**.

## Project Workflow

1. **Data inspection** – examine the dataset structure, data types, summary statistics, and missing values.
2. **Duplicate investigation** – inspect repeated records and repeated input combinations before deciding how to handle them.
3. **Preprocessing** – separate input features from the target, split the data into training and testing sets, and standardize the input features.
4. **Tensor preparation** – convert the processed data into PyTorch tensors.
5. **Model building** – define a feed-forward neural network.
6. **Training** – train the model using a loss function and an optimizer.
7. **Testing** – evaluate predictions on the held-out test set.

## Model Architecture

The neural network has three linear layers of computation:

```
8 input features
       |
       v
  Linear (8 → 2)
       |
      ReLU
       |
       v
  Linear (2 → 1)
       |
       v
Predicted compressive strength
```

- Input layer: 8 features
- Hidden layer: 2 neurons with ReLU activation
- Output layer: 1 predicted value
- Loss function: Mean Squared Error (MSE)
- Optimizer: Stochastic Gradient Descent (SGD)

## Repository Contents

The current repository includes:

- `Concrete_compressive_Strenght_MLmodel.zip` – archive containing the project Python scripts.
- `README.md` – project overview and documentation.
- `.gitignore` – Git ignore rules.

The ZIP archive contains:

- `data_inspection.py` – data inspection and exploratory checks.
- `ML_model.py` – preprocessing, PyTorch model definition, training, and testing workflow.

## Running the Project

1. Download or clone this repository.
2. Extract `Concrete_compressive_Strenght_MLmodel.zip`.
3. Obtain the dataset from the [UCI dataset page](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) and place it where the scripts expect it.
4. Install the Python packages required by the scripts. The project uses Python libraries including:

   - pandas
   - NumPy
   - scikit-learn
   - PyTorch
   - xlrd (for reading the Excel `.xls` dataset)

5. Run `data_inspection.py` first, then run `ML_model.py`.

Exact file paths may need to be adjusted for your local setup.

## Notes and Limitations

- This is a learning project focused on understanding the machine learning workflow and implementing a neural network with PyTorch.
- Repeated records were investigated rather than automatically removed without analysis.
- The current network is intentionally small. Its performance should be compared with other architectures and suitable baseline models before drawing conclusions about its predictive quality.
- Results can depend on the train/test split, model initialization, and training settings.

## Data Source

I-Cheng Yeh, **Concrete Compressive Strength** dataset, UCI Machine Learning Repository.

[Open the dataset and its documentation](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
