### The main file of the Spam-Detector model.
### Made by MACsepehri (100%)

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

class SpamDetectorModel:
    """
        The main class of the Spam-Detector model for predicting spam messages from normal messages.
    """

    def __init__(self, dataset='jngb-labs/sms-spam', logger=False, test_size=0.2, random_state=42, classifier_max_iter=1000):
        if logger: print(f'Loading "{dataset}" dataset from hugging face...')

        self.df = load_dataset(dataset,split="train").to_pandas()
        
        if logger: print('Loading dataset has successfuly done!')
        if logger: print('Loading model...')
        X = self.df['text']
        y = self.df['label']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        self.model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=classifier_max_iter,class_weight="balanced"))
        ])

        self.model.fit(self.X_train, self.y_train)
        if logger: print('Loading model has successfuly done!')


    def model_accuracy(self):
        """
            Return's the model accuracy score from X_test and y_test
        """

        return self.model.score(self.X_test, self.y_test)

    def evaluate(self):
        """
            Print's two values using classification_report and confusion_matrix functions from sklearn.metrics
        """
        
        predictions = self.model.predict(self.X_test)

        print(classification_report(
            self.y_test,
            predictions
        ))

        print(confusion_matrix(
            self.y_test,
            predictions
        ))


    def predict(self, message, threshold=0.4):
        """
            Predicts the message type that is it spam or not.
        """

        probabilities = self.model.predict_proba([message])[0]
        spam_index = list(self.model.classes_).index("spam")
        spam_probability = probabilities[spam_index]
        prediction = "spam" if spam_probability >= threshold else "ham"

        return {
            "prediction": prediction,
            "spam_probability": float(spam_probability)
        }