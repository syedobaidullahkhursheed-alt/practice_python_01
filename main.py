from abc import ABC, abstractmethod  # Abstraction
import random

# =============================================================================
# CLASS 1: ModelConfig — Composition object (used inside models)
# =============================================================================
class ModelConfig:
    """Stores model hyperparameters. Demonstrates: Instance Attributes, Magic Method."""

    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # OOP: Instance Attributes
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        # OOP: Magic Method (__repr__)
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# =============================================================================
# CLASS 2: BaseModel (ABC) — Abstract Base Class
# =============================================================================
class BaseModel(ABC):
    """Abstract base class for all models. Demonstrates: Abstraction, Class Attribute."""

    # OOP: Class Attribute — shared across all instances
    model_count = 0

    def __init__(self, config: ModelConfig):
        # OOP: Composition — BaseModel *owns* a ModelConfig instance
        self.config = config

        # OOP: Class Attribute update
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        # OOP: Abstraction — forces all subclasses to implement train()
        pass

    @abstractmethod
    def evaluate(self, data):
        # OOP: Abstraction — forces all subclasses to implement evaluate()
        pass


# =============================================================================
# CLASS 3: LinearRegressionModel — Concrete subclass of BaseModel
# =============================================================================
class LinearRegressionModel(BaseModel):
    """Linear Regression model. Demonstrates: Single Inheritance, super(), Method Overriding."""

    def __init__(self, learning_rate=0.01, epochs=10):
        # OOP: Composition — create a ModelConfig object owned by this model
        config = ModelConfig("LinearRegression", learning_rate, epochs)

        # OOP: super() — calls parent __init__ to store config & increment count
        super().__init__(config)

    def train(self, data):
        # OOP: Method Overriding — overrides BaseModel.train()
        # OOP: Instance Method
        print(f"LinearRegression: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs "
              f"(lr={self.config.learning_rate})")

    def evaluate(self, data):
        # OOP: Method Overriding — overrides BaseModel.evaluate()
        # OOP: Instance Method
        mse = round(random.uniform(0.01, 0.09), 3)
        print(f"LinearRegression: Evaluation MSE = {mse}")


# =============================================================================
# CLASS 4: NeuralNetworkModel — Concrete subclass of BaseModel
# =============================================================================
class NeuralNetworkModel(BaseModel):
    """Neural Network model. Demonstrates: Single Inheritance, super(), Method Overriding, extra attribute."""

    def __init__(self, learning_rate=0.001, epochs=20, layers=None):
        # OOP: Composition — create a ModelConfig object owned by this model
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)

        # OOP: super() — calls parent __init__ to store config & increment count
        super().__init__(config)

        # OOP: Instance Attribute specific to NeuralNetworkModel
        self.layers = layers if layers is not None else [64, 32, 1]

    def train(self, data):
        # OOP: Method Overriding — different behaviour from LinearRegressionModel
        # OOP: Instance Method
        print(f"NeuralNetwork {self.layers}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs "
              f"(lr={self.config.learning_rate})")

    def evaluate(self, data):
        # OOP: Method Overriding — different metric (Accuracy instead of MSE)
        # OOP: Instance Method
        accuracy = round(random.uniform(85.0, 99.0), 1)
        print(f"NeuralNetwork: Evaluation Accuracy = {accuracy}%")


# =============================================================================
# CLASS 5: DataLoader — Independent utility class
# =============================================================================
class DataLoader:
    """Holds a dataset. Demonstrates: Instance Attribute, Instance Method."""

    def __init__(self, dataset):
        # OOP: Instance Attribute
        self.dataset = dataset

    def get_data(self):
        # OOP: Instance Method
        return self.dataset


# =============================================================================
# CLASS 6: Trainer — Orchestrates the training pipeline
# =============================================================================
class Trainer:
    """Runs the full train → evaluate pipeline. Demonstrates: Aggregation, Polymorphism."""

    def __init__(self, model: BaseModel, loader: DataLoader):
        # OOP: Aggregation — Trainer *receives* DataLoader externally (doesn't own it)
        # OOP: Aggregation — Trainer *receives* BaseModel externally
        self.model = model
        self.loader = loader

    def run(self):
        # OOP: Polymorphism — run() works with ANY BaseModel subclass
        #      (LinearRegressionModel or NeuralNetworkModel) without knowing the type
        # OOP: Instance Method
        print(f"\n--- Training {self.model.config.model_name} ---")
        data = self.loader.get_data()
        self.model.train(data)    # Polymorphic call
        self.model.evaluate(data) # Polymorphic call


# =============================================================================
# MAIN — Entry point
# =============================================================================
if __name__ == "__main__":

    # --- Create models ---
    lr_model = LinearRegressionModel(learning_rate=0.01, epochs=10)
    nn_model = NeuralNetworkModel(learning_rate=0.001, epochs=20, layers=[64, 32, 1])

    # Print config via __repr__ (Magic Method)
    print(lr_model.config)
    print(nn_model.config)

    # Class attribute: total models created
    print(f"Models created: {BaseModel.model_count}")

    # --- Create DataLoader (used as Aggregation inside Trainer) ---
    loader = DataLoader(dataset=[1.2, 3.4, 2.1, 5.6, 4.3])

    # --- Create Trainers and run pipeline (Polymorphism in action) ---
    trainer1 = Trainer(model=lr_model, loader=loader)
    trainer1.run()

    trainer2 = Trainer(model=nn_model, loader=loader)
    trainer2.run()