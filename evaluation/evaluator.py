import time

class Evaluator:

    def evaluate(self, answer, context, latency):

        relevance = len(context) / 1000
        faithfulness = 1 if answer in context else 0

        return {
            "relevance_score": relevance,
            "faithfulness_score": faithfulness,
            "latency": latency
        }