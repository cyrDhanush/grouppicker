import embedPicker
import localLLMConnector as llm

PREDEFINED_GROUPS_FILE = "groups.txt"
EMBED_MINILM_PATH = "all-MiniLM-L6-v2"
# INPUT_PRODUCTS_FILE = ""
PICK_COUNT = 10

embedPicker.build_and_save_index(PREDEFINED_GROUPS_FILE)

def pickGroup(productDescription):
    topGroups = embedPicker.pickGroupFromEmbedding(productDescription)
    print(topGroups)
    finalResult = llm.pickGroupByLLM(productDescription, topGroups)
    print(finalResult)


pickGroup("""Tomato Sauce""")


# git clone https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2


