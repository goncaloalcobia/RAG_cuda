# RAG_CUDA

This project builds a Retrieval Augmented Generation (RAG) system for the **CUDA Runtime API**.

- The folder **`webScraping/`** contains the scripts needed to scrape the CUDA documentation (e.g. `scrapCode.py`, `scrapGeneral.py`, `scrapModules.py`, `scrapVariables.py`).  
- Running these scripts will generate the dataset inside the **`./data/`** folder.  
- The folder **`RAG/`** contains the RAG model:  
  - `llm_embed_test.ipynb` → test notebook for embedding models (e.g., running on Docker).  
  - `RAG_basic.ipynb` → main RAG implementation for CUDA.  

Other files can be ignored.
