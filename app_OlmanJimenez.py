import json
import os
from pathlib import Path
from typing import List, Dict, Any

from elasticsearch import Elasticsearch
from sentence_splitter import SentenceSplitter
from sentence_transformers import SentenceTransformer

ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200")
INPUT_DIR = os.getenv("INPUT_DIR", "/app/input")
INDEX_NAME = os.getenv("INDEX_NAME", "documents")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Simple sentence embeddings model
model = SentenceTransformer(EMBEDDING_MODEL)

# Sentence Splitter
splitter = SentenceSplitter(language="en")


def create_index(es: Elasticsearch, index_name: str) -> None:
    # Create the index if it does not exist.
    if es.indices.exists(index=index_name):
        return

    mapping = {
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                # TODO: Complete the mapping with the required fields and types.
                "title": {"type": "text"},
                "description": {"type": "text"},           #descripcion
                "authors": {"type": "keyword"},            #autores
                "first_publish_year": {"type": "integer"}, #año de publicacion
                "subjects": {"type": "text"},              #temas
                "language": {"type": "keyword"},           #idioma
                "openlibrary_url": {"type": "keyword"},    #url
                "embedding": {
                    "type": "dense_vector",
                    "dims": 384 # Adjust the dimensions where required.
                }
            }
        }
    }

    es.indices.create(index=index_name, body=mapping)
    print(f"Created index: {index_name}")


def load_json_files(input_dir: str) -> List[Dict[str, Any]]:
    documents = []
    for path in Path(input_dir).glob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            documents.append(json.load(f))
    return documents


def split_into_chunks(text: str, max_sentences: int = 5) -> List[str]:
    # Split the text into small chunks.
    sentences = splitter.split(text)
    chunks = []

    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i:i + max_sentences]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def generate_embedding(text: str) -> List[float]:
    # TODO: Create the required code to generate text embeddings.
    embedding = model.encode(text) #Codifica el texto
    return embedding.tolist()      #Retorna una lista con la codificacion
    
def clean_text(text: str) -> str:    #Funcion para ignorara y reemplazar caracteres no ASCII
    return text.encode("ascii", "ignore").decode("ascii")
 
def proccess_documents(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    # TODO: Complete the required code to process each document:
    # Split the document into chunks
    # Generate an embedding for each chunk
    # Add the embeddings to a new document along with the remaining fields
    # Filter and replace non-ASCII characters
    # Ensure that subjects are capitalized


    doc_id = document.get("id")
    title = document.get("title", "")
    description = document.get("description", "")

    if not doc_id or not description:
        raise ValueError("Document must contain at least 'id' and 'description'")
        
    authors = [clean_text(a) for a in document.get("authors", [])]
    first_publish_year = document.get("first_publish_year")
    subjects = [clean_text(s).capitalize() for s in document.get("subjects", [])]
    language = document.get("language", "")
    openlibrary_url = document.get("openlibrary_url", "")

    chunks = split_into_chunks(description)
    result = []

    for idx, chunk in enumerate(chunks):
        embedding = generate_embedding(chunk)
        result.append({
            "doc_id": str(doc_id),
            "chunk_id": f"{doc_id}-{idx}",
            "title": title,
            "description": chunk,
            "authors": authors,
            "first_publish_year": first_publish_year,
            "subjects": subjects,
            "language": language,
            "openlibrary_url": openlibrary_url,
            "embedding": embedding
        })

    return result


def index_documents(es: Elasticsearch, index_name: str, docs: List[Dict[str, Any]]):
    # TODO: Index documents into Elasticsearch
    for doc in docs:
        es.index(index=index_name, id=doc["chunk_id"], body=doc)
    print(f"Indexed {len(docs)} documents into {index_name}")



def semantic_search(es: Elasticsearch, index_name: str, query_text: str, k: int = 3) -> Dict[str, Any]:
    # Query to perform semantic search
    query_vector = generate_embedding(query_text)

    body = {
        "knn": {
            "field": "embedding",
            "query_vector": query_vector,
            "k": k,
            "num_candidates": 10
        },
        "_source": ["doc_id", "chunk_id", "title", "description"]
    }

    return es.search(index=index_name, body=body)


def main() -> None:
    es = Elasticsearch(ELASTICSEARCH_URL)
    create_index(es, INDEX_NAME)
    documents = load_json_files(INPUT_DIR)

    if not documents:
        print("No JSON files found.")
        return

    for document in documents:
        built_docs = proccess_documents(document)
        index_documents(es, INDEX_NAME, built_docs)

    print("Semantic search: examples")

    # TODO: Create several semantic search queries and print the results.
    # Use the function semantic_search()
    queries = [                                   #Query para el JSON del libro Sister Carrie
    "novelas sobre mujeres jóvenes en Nueva York",
    "ficción psicológica ambientada en Chicago",
    "libros de Theodore Dreiser",
    "historias de independencia femenina en el siglo XIX",
    "literatura americana sobre relaciones hombre-mujer"
]
    
    for q in queries:
        #Print para la salida de cada Query
        print(f"\nQuery: {q}")                            #Query de la lista queries
        results = semantic_search(es, INDEX_NAME, q, k=3)
        for hit in results["hits"]["hits"]:
            source = hit["_source"]
            print(f"- Title: {source.get('title', 'N/A')}")                     #Titulo del libro
            print(f"  Description: {source.get('description', '')[:150]}...")   #Descripcion
            print(f"  Authors: {', '.join(source.get('authors', []))}")         #Autores
            print(f"  Year: {source.get('first_publish_year', 'N/A')}")         #Año de publicacion
            print(f"  Subjects: {', '.join(source.get('subjects', []))}")       #Temas
            print(f"  URL: {source.get('openlibrary_url', 'N/A')}")             #URL


if __name__ == "__main__":
    main()