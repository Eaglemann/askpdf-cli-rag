from typing import List, Dict, Any, Generator

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from pdf_qa.config import settings


class RAGSystem:
    """Retrieval-Augmented Generation pipeline with hybrid search."""
    
    def __init__(self, use_hybrid: bool = True):
        """
        Initialize RAG system.
        
        Args:
            use_hybrid: Enable BM25 + Vector hybrid search (slower init, better results)
            
        Raises:
            ValueError: If vector DB doesn't exist.
        """
        if not settings.DB_DIR.exists():
            raise ValueError(
                f"Vector DB not found at {settings.DB_DIR}. Run ingestion first:\n"
                "  python -m pdf_qa.ingest"
            )

        # Initialize embeddings
        self.embedding_function = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
        
        # Initialize vector store
        try:
            self.vectorstore = Chroma(
                persist_directory=str(settings.DB_DIR),
                embedding_function=self.embedding_function,
                collection_name="pdf_qa_collection"
            )
        except Exception as e:
            raise ValueError(f"Failed to load vector DB: {e}")
        
        # Build retriever
        self.retriever = self._build_retriever(use_hybrid)
        
        # Initialize LLM
        self.llm = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
        )
        
        # Build chains
        self.history_aware_retriever = self._build_history_aware_retriever()
        self.rag_chain = self._build_rag_chain()

    def _build_retriever(self, use_hybrid: bool):
        """Build hybrid or vector-only retriever."""
        chroma_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": settings.SEARCH_K}
        )
        
        if not use_hybrid:
            return chroma_retriever
        
        # Build BM25 index
        print(f"Building BM25 index...")
        try:
            all_docs_data = self.vectorstore.get()
            
            if not all_docs_data['documents']:
                print("No documents found, using vector-only retrieval")
                return chroma_retriever
            
            docs = [
                Document(page_content=text, metadata=meta)
                for text, meta in zip(
                    all_docs_data['documents'], 
                    all_docs_data['metadatas']
                )
            ]
            
            bm25_retriever = BM25Retriever.from_documents(docs)
            bm25_retriever.k = settings.SEARCH_K
            
            # Hybrid: 50% keyword, 50% semantic
            return EnsembleRetriever(
                retrievers=[bm25_retriever, chroma_retriever],
                weights=[0.5, 0.5]
            )
            
        except Exception as e:
            print(f"BM25 init failed, using vector-only: {e}")
            return chroma_retriever

    def _build_history_aware_retriever(self):
        """Create retriever that reformulates questions based on chat history."""
        contextualize_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "Given chat history and the latest question which might reference "
             "context in the chat history, formulate a standalone question. "
             "Do NOT answer it, just reformulate if needed or return as-is."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        return create_history_aware_retriever(
            self.llm, self.retriever, contextualize_prompt
        )

    def _build_rag_chain(self):
        """Create the full RAG chain."""
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a research assistant. Answer clearly and concisely using "
             "the context below.\n\n"
             "Context:\n{context}\n\n"
             "If the answer isn't in the documents, say so politely. "
             "Cite sources when possible (e.g., 'According to [filename]...')."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        return create_retrieval_chain(
            self.history_aware_retriever, 
            question_answer_chain
        )

    def stream_answer(
        self, 
        question: str, 
        chat_history: List[BaseMessage] | None = None
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream answer from RAG pipeline.
        
        Args:
            question: User question
            chat_history: Previous conversation messages
            
        Yields:
            Dicts with 'answer' (text chunks) or 'sources' (metadata)
        """
        chat_history = chat_history or []
        
    def _is_global_query(self, question: str) -> bool:
        """Detect global summary requests."""
        q_lower = question.lower()
        return any(phrase in q_lower for phrase in settings.GLOBAL_SUMMARY_QUERIES)

    def _get_global_context(self) -> str:
        """Get first page of each document for summary context."""
        try:
            all_metas = self.vectorstore.get()['metadatas']
            unique_files = sorted(set(m['source_file'] for m in all_metas if m))
            
            summaries = []
            for file in unique_files:
                # Get page 0 
                # Use specific $and query to ensure robust filtering
                results = self.vectorstore.get(
                    where={"$and": [{"source_file": file}, {"page": 0}]},
                    limit=1,
                    include=["documents"]
                )
                
                # Fallback to any chunk if page 0 missing
                if not results['documents']:
                    results = self.vectorstore.get(
                        where={"source_file": file},
                        limit=1,
                        include=["documents"]
                    )
                    
                if results['documents']:
                    # Clean up newlines for cleaner context injection
                    content = results['documents'][0][:800].replace("\n", " ")
                    summaries.append(f"**{file}**\n{content}")
            
            return "\n\n".join(summaries)
        except Exception as e:
            print(f"Error fetching global context: {e}")
            return ""

    def stream_answer(
        self, 
        question: str, 
        chat_history: List[BaseMessage] | None = None
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream answer from RAG pipeline.
        
        Args:
            question: User question
            chat_history: Previous conversation messages
            
        Yields:
            Dicts with 'answer' (text chunks) or 'sources' (metadata)
        """
        chat_history = chat_history or []
        
        # SPECIAL CASE: Global Summary
        if self._is_global_query(question):
            context = self._get_global_context()
            
            # Direct LLM call
            prompt = (
                f"Based on the following research paper summaries, {question}:\n\n"
                f"{context}\n\n"
                "Provide a concise summary of the collection."
            )
            
            # Streaming direct generation
            for chunk in self.llm.stream(prompt):
                yield {"answer": chunk.content}
            
            # Return "All Documents" as source
            yield {"sources": [{"source": "All Documents", "page": "-"}]}
            return

        # Normal RAG flow
        seen_sources = set()
        for chunk in self.rag_chain.stream({
            "input": question, 
            "chat_history": chat_history
        }):
            if "answer" in chunk:
                yield {"answer": chunk["answer"]}
            
            if "context" in chunk:
                # Deduplicate sources by page_content hash
                unique_sources = []
                for doc in chunk["context"]:
                    doc_hash = hash(doc.page_content)
                    if doc_hash not in seen_sources:
                        seen_sources.add(doc_hash)
                        unique_sources.append(doc.metadata)
                
                if unique_sources:
                    yield {"sources": unique_sources}

    def get_relevant_docs(self, question: str, k: int = settings.SEARCH_K) -> List[Document]:
        """Retrieve relevant documents without LLM call (for debugging)."""
        return self.retriever.invoke(question)[:k]