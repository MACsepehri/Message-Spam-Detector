from model import SpamDetectorModel

spam_detector = SpamDetectorModel(logger=True)
spam_detector.evaluate()
prediction = spam_detector.predict('You have won 10000 dollors!')
print(prediction)