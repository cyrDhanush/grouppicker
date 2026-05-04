def pickGroupByLLM(productDescription, groups):
    finalGroups = ""
    for i in range(len(groups)):
        finalGroups+=f"{i+1}. {groups[i]}\n"
    result = callLLM(
        f"""You are a product classification system.
        Your task is to select the most relevant product group from the given candidate groups.

        ### Rules:

        * You MUST choose only from the provided candidate groups.
        * Do NOT invent or modify any group.
        * Use only the product description for reasoning.
        * If none of the groups match confidently, return "NONE".
        * Prefer the most specific (deepest) category.

        ### Output Format (STRICT JSON ONLY):

        {
        "selected_group": "<exact group string OR NONE>",
        "confidence": "<high | medium | low>"
        }

        ---

        ### Product Description:

        {productDescription}

        ---

        ### Candidate Groups:
        {finalGroups}
        """
    )
    return result

def callLLM(prompt):
    return ""