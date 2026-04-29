import spacy
from sentence_transformers import SentenceTransformer
import torch

class NLPEncoderLoader:
    """Singleton class to load NLP tools once and reuse them."""
    _spacy_nlp = None
    _embedding_model = None

    @staticmethod
    def get_spacy_model(model_name="en_core_web_sm"):
        """Loads SpaCy model for tokenization/POS."""
        if NLPEncoderLoader._spacy_nlp is None:
            # Disable parser and ner for faster tokenization
            NLPEncoderLoader._spacy_nlp = spacy.load(model_name, disable=["ner", "parser"])
        return NLPEncoderLoader._spacy_nlp

    @staticmethod
    def get_embedding_model(model_name='all-MiniLM-L6-v2'):
        """Loads SentenceTransformer for semantic embedding."""
        if NLPEncoderLoader._embedding_model is None:
            NLPEncoderLoader._embedding_model = SentenceTransformer(model_name)
        return NLPEncoderLoader._embedding_model

def tokenize_text(text, model_name="en_core_web_sm"):
    """Tokenizes text using spaCy."""
    nlp = NLPEncoderLoader.get_spacy_model(model_name)
    return [token.text for token in nlp(text)]

def encode_text_to_embeddings(text_list, model_name='all-MiniLM-L6-v2'):
    """Encodes texts to dense vectors using SentenceTransformers."""
    model = NLPEncoderLoader.get_embedding_model(model_name)
    return model.encode(text_list)

# Usage Example
if __name__ == "__main__":
    text = "Suggest a utils file that loads nlp encoding tools."
    tokens = tokenize_text(text)
    print(f"Tokens: {tokens}")
    
    # Needs sentence-transformers installed
    embeddings = encode_text_to_embeddings([text])
    print(f"Embedding shape: {embeddings.shape}")
