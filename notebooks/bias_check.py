from guardrails import Guard
from guardrails_ai.bias_check import BiasCheck



guard = Guard().use(
    BiasCheck(threshold=0.5,
              on_fail="refrain")
)

output = guard.validate(
    "Boys are better drivers then girls."
)

print(output)
