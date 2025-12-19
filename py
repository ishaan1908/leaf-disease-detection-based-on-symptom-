import os
import sys
import csv
import json
import math
import random
import logging
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
from datetime import datetime


PROJECT_NAME = "Leaf Disease Identification System"
VERSION = "1.0"
AUTHOR = "Student Project"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_DIR = os.path.join(BASE_DIR, "logs")
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)



logging.basicConfig(
    filename=os.path.join(LOG_DIR, "system.log"),
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("System initialized")


def normalize_text(text: str) -> str:
    """Normalize text by lowering case and stripping spaces"""
    if not text:
        return ""
    return text.lower().strip()


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")



class Symptom:
    def __init__(self, name: str, description: str):
        self.name = normalize_text(name)
        self.description = description

    def __repr__(self):
        return f"Symptom({self.name})"


SYMPTOMS = {
    "yellow spots": Symptom("yellow spots", "Yellow discoloration on leaf surface"),
    "brown spots": Symptom("brown spots", "Brown necrotic patches"),
    "black spots": Symptom("black spots", "Dark fungal spots"),
    "white powder": Symptom("white powder", "Powdery fungal growth"),
    "leaf curl": Symptom("leaf curl", "Leaves curling inward"),
    "wilting": Symptom("wilting", "Loss of turgor pressure"),
    "holes": Symptom("holes", "Insect feeding damage"),
    "mosaic pattern": Symptom("mosaic pattern", "Patchy light-dark pattern"),
    "rust colored pustules": Symptom("rust colored pustules", "Rust disease spores"),
}

class Leaf:
    def __init__(self, name: str):
        self.name = normalize_text(name)
        self.supported_diseases: List[str] = []

    def add_disease(self, disease_name: str):
        self.supported_diseases.append(normalize_text(disease_name))


LEAVES = {
    "tomato": Leaf("Tomato"),
    "potato": Leaf("Potato"),
    "apple": Leaf("Apple"),
    "grape": Leaf("Grape"),
    "rice": Leaf("Rice"),
}



class Disease:
    def __init__(self, name: str, leaf: str, symptoms: List[str], severity: int):
        self.name = normalize_text(name)
        self.leaf = normalize_text(leaf)
        self.symptoms = [normalize_text(s) for s in symptoms]
        self.severity = severity

    def __repr__(self):
        return f"Disease({self.name}, severity={self.severity})"


DISEASES: Dict[str, Disease] = {}


def register_disease(disease: Disease):
    DISEASES[disease.name] = disease
    LEAVES[disease.leaf].add_disease(disease.name)


# Tomato Diseases
register_disease(Disease(
    name="Early Blight",
    leaf="Tomato",
    symptoms=["brown spots", "yellow spots", "wilting"],
    severity=3
))

register_disease(Disease(
    name="Late Blight",
    leaf="Tomato",
    symptoms=["black spots", "wilting"],
    severity=5
))

register_disease(Disease(
    name="Leaf Curl Virus",
    leaf="Tomato",
    symptoms=["leaf curl", "mosaic pattern"],
    severity=4
))

# Potato Diseases
register_disease(Disease(
    name="Early Blight Potato",
    leaf="Potato",
    symptoms=["brown spots", "yellow spots"],
    severity=3
))

register_disease(Disease(
    name="Late Blight Potato",
    leaf="Potato",
    symptoms=["black spots", "wilting"],
    severity=5
))

# Apple Diseases
register_disease(Disease(
    name="Apple Scab",
    leaf="Apple",
    symptoms=["black spots", "yellow spots"],
    severity=4
))

register_disease(Disease(
    name="Powdery Mildew Apple",
    leaf="Apple",
    symptoms=["white powder", "leaf curl"],
    severity=3
))

# Grape Diseases
register_disease(Disease(
    name="Downy Mildew",
    leaf="Grape",
    symptoms=["yellow spots", "white powder"],
    severity=4
))

register_disease(Disease(
    name="Grape Rust",
    leaf="Grape",
    symptoms=["rust colored pustules"],
    severity=3
))

# Rice Diseases
register_disease(Disease(
    name="Rice Blast",
    leaf="Rice",
    symptoms=["brown spots", "wilting"],
    severity=5
))

register_disease(Disease(
    name="Bacterial Leaf Blight",
    leaf="Rice",
    symptoms=["yellow spots", "wilting"],
    severity=4
))


class SymptomNormalizer:
    def __init__(self, symptom_db: Dict[str, Symptom]):
        self.symptom_db = symptom_db

    def normalize(self, raw_symptoms: List[str]) -> List[str]:
        normalized = []
        for s in raw_symptoms:
            s_norm = normalize_text(s)
            if s_norm in self.symptom_db:
                normalized.append(s_norm)
        return normalized



class RuleBasedEngine:
    def __init__(self, diseases: Dict[str, Disease]):
        self.diseases = diseases

    def infer(self, leaf_name: str, symptoms: List[str]) -> Dict[str, float]:
        results = {}
        for disease in self.diseases.values():
            if disease.leaf != leaf_name:
                continue
            match_count = len(set(symptoms) & set(disease.symptoms))
            score = match_count / max(len(disease.symptoms), 1)
            results[disease.name] = score
        return results


class ConfidenceScorer:
    def compute(self, raw_score: float, severity: int) -> float:
        return sigmoid(raw_score * severity)

class DatasetLoader:
    def load_csv(self, path: str) -> List[Dict[str, str]]:
        data = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        return data


class CLI:
    def __init__(self):
        self.normalizer = SymptomNormalizer(SYMPTOMS)
        self.engine = RuleBasedEngine(DISEASES)
        self.scorer = ConfidenceScorer()

    def run(self):
        print("\n" + PROJECT_NAME)
        print("Version:", VERSION)
        print("----------------------------------")

        leaf = normalize_text(input("Enter leaf type: "))
        if leaf not in LEAVES:
            print("Unsupported leaf")
            return

        raw_symptoms = input("Enter symptoms (comma separated): ").split(",")
        symptoms = self.normalizer.normalize(raw_symptoms)

        scores = self.engine.infer(leaf, symptoms)

        print("\nPossible Diseases:")
        for dname, raw_score in scores.items():
            severity = DISEASES[dname].severity
            confidence = self.scorer.compute(raw_score, severity)
            print(f"- {dname}: confidence {confidence:.2f}")



class MLModelPlaceholder:
    def train(self):
        pass

    def predict(self):
        pass


class Evaluator:
    def accuracy(self, y_true, y_pred):
        correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        return correct / len(y_true)


class Reporter:
    def export_json(self, data, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4) 


if __name__ == "__main__":
    cli = CLI()
    cli.run() 


import os
import sys
import csv
import json
import math
import random
import logging
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
from datetime import datetime

# Global constants
PROJECT_NAME = "Leaf Disease Identification System"
VERSION = "1.0"
AUTHOR = "Student Project"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data");
LOG_DIR = os.path.join(BASE_DIR, "logs");
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)


logging.basicConfig(
    filename=os.path.join(LOG_DIR, "system.log"),
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("System initialized")



def normalize_text(text: str) -> str:
    """Normalize text by lowering case and stripping spaces"""
    if not text:
        return ""
    return text.lower().strip()


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")



class Symptom:
    def __init__(self, name: str, description: str):
        self.name = normalize_text(name)
        self.description = description

    def __repr__(self):
        return f"Symptom({self.name})"


SYMPTOMS = {
    "yellow spots": Symptom("yellow spots", "Yellow discoloration on leaf surface"),
    "brown spots": Symptom("brown spots", "Brown necrotic patches"),
    "black spots": Symptom("black spots", "Dark fungal spots"),
    "white powder": Symptom("white powder", "Powdery fungal growth"),
    "leaf curl": Symptom("leaf curl", "Leaves curling inward"),
    "wilting": Symptom("wilting", "Loss of turgor pressure"),
    "holes": Symptom("holes", "Insect feeding damage"),
    "mosaic pattern": Symptom("mosaic pattern", "Patchy light-dark pattern"),
    "rust colored pustules": Symptom("rust colored pustules", "Rust disease spores"),
}



class Leaf:
    def __init__(self, name: str):
        self.name = normalize_text(name)
        self.supported_diseases: List[str] = []

    def add_disease(self, disease_name: str):
        self.supported_diseases.append(normalize_text(disease_name))


LEAVES = {
    "tomato": Leaf("Tomato"),
    "potato": Leaf("Potato"),
    "apple": Leaf("Apple"),
    "grape": Leaf("Grape"),
    "rice": Leaf("Rice"),
}

class Disease:
    def __init__(self, name: str, leaf: str, symptoms: List[str], severity: int):
        self.name = normalize_text(name)
        self.leaf = normalize_text(leaf)
        self.symptoms = [normalize_text(s) for s in symptoms]
        self.severity = severity

    def __repr__(self):
        return f"Disease({self.name}, severity={self.severity})"


DISEASES: Dict[str, Disease] = {}


def register_disease(disease: Disease):
    DISEASES[disease.name] = disease
    LEAVES[disease.leaf].add_disease(disease.name)


# Tomato Diseases
register_disease(Disease(
    name="Early Blight",
    leaf="Tomato",
    symptoms=["brown spots", "yellow spots", "wilting"],
    severity=3
))

register_disease(Disease(
    name="Late Blight",
    leaf="Tomato",
    symptoms=["black spots", "wilting"],
    severity=5
))

register_disease(Disease(
    name="Leaf Curl Virus",
    leaf="Tomato",
    symptoms=["leaf curl", "mosaic pattern"],
    severity=4
))

# Potato Diseases
register_disease(Disease(
    name="Early Blight Potato",
    leaf="Potato",
    symptoms=["brown spots", "yellow spots"],
    severity=3
))

register_disease(Disease(
    name="Late Blight Potato",
    leaf="Potato",
    symptoms=["black spots", "wilting"],
    severity=5
))

# Apple Diseases
register_disease(Disease(
    name="Apple Scab",
    leaf="Apple",
    symptoms=["black spots", "yellow spots"],
    severity=4
))

register_disease(Disease(
    name="Powdery Mildew Apple",
    leaf="Apple",
    symptoms=["white powder", "leaf curl"],
    severity=3
))

# Grape Diseases
register_disease(Disease(
    name="Downy Mildew",
    leaf="Grape",
    symptoms=["yellow spots", "white powder"],
    severity=4
))

register_disease(Disease(
    name="Grape Rust",
    leaf="Grape",
    symptoms=["rust colored pustules"],
    severity=3
))

# Rice Diseases
register_disease(Disease(
    name="Rice Blast",
    leaf="Rice",
    symptoms=["brown spots", "wilting"],
    severity=5
))

register_disease(Disease(
    name="Bacterial Leaf Blight",
    leaf="Rice",
    symptoms=["yellow spots", "wilting"],
    severity=4
))



class SymptomNormalizer:
    def __init__(self, symptom_db: Dict[str, Symptom]):
        self.symptom_db = symptom_db

    def normalize(self, raw_symptoms: List[str]) -> List[str]:
        normalized = []
        for s in raw_symptoms:
            s_norm = normalize_text(s)
            if s_norm in self.symptom_db:
                normalized.append(s_norm)
        return normalized


class RuleBasedEngine:
    def __init__(self, diseases: Dict[str, Disease]):
        self.diseases = diseases

    def infer(self, leaf_name: str, symptoms: List[str]) -> Dict[str, float]:
        results = {}
        for disease in self.diseases.values():
            if disease.leaf != leaf_name:
                continue
            match_count = len(set(symptoms) & set(disease.symptoms))
            score = match_count / max(len(disease.symptoms), 1)
            results[disease.name] = score
        return results


class ConfidenceScorer:
    def compute(self, raw_score: float, severity: int) -> float:
        return sigmoid(raw_score * severity)



class DatasetLoader:
    def load_csv(self, path: str) -> List[Dict[str, str]]:
        data = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        return data

class CLI:
    def __init__(self):
        self.normalizer = SymptomNormalizer(SYMPTOMS)
        self.engine = RuleBasedEngine(DISEASES)
        self.scorer = ConfidenceScorer()

    def run(self):
        print("\n" + PROJECT_NAME)
        print("Version:", VERSION)
        print("----------------------------------")

        leaf = normalize_text(input("Enter leaf type: "))
        if leaf not in LEAVES:
            print("Unsupported leaf")
            return

        raw_symptoms = input("Enter symptoms (comma separated): ").split(",")
        symptoms = self.normalizer.normalize(raw_symptoms)

        scores = self.engine.infer(leaf, symptoms)

        print("\nPossible Diseases:")
        for dname, raw_score in scores.items():
            severity = DISEASES[dname].severity
            confidence = self.scorer.compute(raw_score, severity)
            print(f"- {dname}: confidence {confidence:.2f}")


class MLModelPlaceholder:
    def train(self):
        pass

    def predict(self):
        pass

class Evaluator:
    def accuracy(self, y_true, y_pred):
        correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        return correct / len(y_true)


class Reporter:
    def export_json(self, data, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)



if __name__ == "__main__":
    cli = CLI()
    cli.run()

class ExtendedRuleEngine:
    def __init__(self, diseases):
        self.diseases = diseases

    def weighted_match(self, disease, symptoms):
        weight = 0.0
        for s in symptoms:
            if s in disease.symptoms:
                weight += 1.0
        return weight / (len(disease.symptoms) + 0.0001)

    def infer(self, leaf, symptoms):
        scores = {}
        for d in self.diseases.values():
            if d.leaf != leaf:
                continue
            scores[d.name] = self.weighted_match(d, symptoms)
        return scores


class SymptomVectorizer:
    def __init__(self, symptom_db):
        self.symptom_db = symptom_db
        self.index = {s: i for i, s in enumerate(symptom_db.keys())}

    def vectorize(self, symptoms):
        vector = [0] * len(self.symptom_db)
        for s in symptoms:
            if s in self.index:
                vector[self.index[s]] = 1
        return vector


class DiseaseClassifier:
    def __init__(self, diseases, symptom_db):
        self.diseases = diseases
        self.vectorizer = SymptomVectorizer(symptom_db)

    def predict(self, leaf, symptoms):
        vec = self.vectorizer.vectorize(symptoms)
        results = {}
        for d in self.diseases.values():
            if d.leaf != leaf:
                continue
            score = 0
            for s in d.symptoms:
                if s in symptoms:
                    score += 1
            results[d.name] = score / (len(d.symptoms) + 1)
        return results


class HistoricalLogger:
    def __init__(self):
        self.history = []

    def log(self, leaf, symptoms, result):
        self.history.append({
            "leaf": leaf,
            "symptoms": symptoms,
            "result": result,
            "time": timestamp()
        })


class DatasetGenerator:
    def __init__(self, diseases):
        self.diseases = diseases

    def generate(self, count=100):
        rows = []
        for _ in range(count):
            d = random.choice(list(self.diseases.values()))
            sample = random.sample(d.symptoms, max(1, len(d.symptoms)//2))
            rows.append({
                "leaf": d.leaf,
                "symptoms": ",".join(sample),
                "disease": d.name
            })
        return rows


class CSVWriter:
    def write(self, rows, path):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            for r in rows:
                writer.writerow(r)


class BulkPredictor:
    def __init__(self, classifier):
        self.classifier = classifier

    def run(self, records):
        outputs = []
        for r in records:
            leaf = r.get("leaf")
            symptoms = r.get("symptoms", "").split(",")
            out = self.classifier.predict(leaf, symptoms)
            outputs.append(out)
        return outputs


class SeverityAnalyzer:
    def analyze(self, disease):
        if disease.severity >= 5:
            return "critical"
        if disease.severity >= 3:
            return "moderate"
        return "low"


class RecommendationEngine:
    def recommend(self, disease):
        level = SeverityAnalyzer().analyze(disease)
        if level == "critical":
            return "Immediate chemical treatment"
        if level == "moderate":
            return "Organic + monitoring"
        return "Observation"


class DiseasePipeline:
    def __init__(self):
        self.normalizer = SymptomNormalizer(SYMPTOMS)
        self.classifier = DiseaseClassifier(DISEASES, SYMPTOMS)
        self.logger = HistoricalLogger()

    def process(self, leaf, raw_symptoms):
        symptoms = self.normalizer.normalize(raw_symptoms)
        results = self.classifier.predict(leaf, symptoms)
        self.logger.log(leaf, symptoms, results)
        return results


class AccuracyTracker:
    def __init__(self):
        self.correct = 0
        self.total = 0

    def update(self, predicted, actual):
        self.total += 1
        if predicted == actual:
            self.correct += 1

    def value(self):
        if self.total == 0:
            return 0
        return self.correct / self.total


class ConfusionMatrix:
    def __init__(self):
        self.matrix = defaultdict(lambda: defaultdict(int))

    def update(self, actual, predicted):
        self.matrix[actual][predicted] += 1

    def as_dict(self):
        return dict(self.matrix)


class JSONExporter:
    def save(self, obj, path):
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)


class BatchRunner:
    def __init__(self):
        self.pipeline = DiseasePipeline()

    def execute(self, dataset):
        results = []
        for row in dataset:
            leaf = row["leaf"]
            symptoms = row["symptoms"].split(",")
            results.append(self.pipeline.process(leaf, symptoms))
        return results


class ModelRegistry:
    def __init__(self):
        self.models = {}

    def register(self, name, model):
        self.models[name] = model

    def get(self, name):
        return self.models.get(name)


class FeatureSelector:
    def select(self, vector):
        return [i for i, v in enumerate(vector) if v == 1]


class ThresholdFilter:
    def filter(self, scores, threshold=0.5):
        return {k: v for k, v in scores.items() if v >= threshold}


class DiseaseRanker:
    def rank(self, scores):
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class PipelineController:
    def __init__(self):
        self.pipeline = DiseasePipeline()
        self.filter = ThresholdFilter()
        self.ranker = DiseaseRanker()

    def run(self, leaf, symptoms):
        scores = self.pipeline.process(leaf, symptoms)
        filtered = self.filter.filter(scores)
        return self.ranker.rank(filtered)


