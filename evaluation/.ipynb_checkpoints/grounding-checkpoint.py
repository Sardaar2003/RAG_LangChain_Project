class GroundingCheck:

    def check(self, answer, context):
        return answer[:50] in context
