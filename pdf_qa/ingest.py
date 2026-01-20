import os
import shutil
import time
from typing import List
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from pdf_qa.config import settings

console = Console()

def load_documents() -> List:
    """Load all PDFs with error tracking."""
    documents = []
    pdf_files = list(settings.DATA_DIR.glob("*.pdf"))
    
    if not pdf_files:
        console.print(f"[yellow]No PDFs in {settings.DATA_DIR}[/yellow]")
        return []

    failed = []
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn()) as progress:
        task = progress.add_task("Loading PDFs...", total=len(pdf_files))
        
        for pdf_path in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_path))
                docs = loader.load()
                # Add source metadata for tracking
                for doc in docs:
                    doc.metadata["source_file"] = pdf_path.name
                documents.extend(docs)
            except Exception as e:
                console.print(f"[red]✗ {pdf_path.name}: {e}[/red]")
                failed.append(pdf_path.name)
            finally:
                progress.advance(task)
    
    if failed:
        console.print(f"[yellow]Failed: {', '.join(failed)}[/yellow]")
    console.print(f"[green]✓ Loaded {len(documents)} pages from {len(pdf_files) - len(failed)} PDFs[/green]")
    return documents

def chunk_documents(documents: List, embedding_function) -> List:
    """Split documents using provided embeddings."""
    console.print(f"[bold]Chunking ({settings.CHUNK_THRESHOLD_TYPE}={settings.CHUNK_THRESHOLD_AMOUNT})...[/bold]")
    
    text_splitter = SemanticChunker(
        embedding_function,
        breakpoint_threshold_type=settings.CHUNK_THRESHOLD_TYPE, 
        breakpoint_threshold_amount=settings.CHUNK_THRESHOLD_AMOUNT
    )
    
    with Progress(SpinnerColumn(), TextColumn("{task.description}")) as progress:
        progress.add_task("Splitting documents...")
        chunks = text_splitter.split_documents(documents)
    
    console.print(f"[green]✓ Created {len(chunks)} chunks[/green]")
    return chunks

def create_vector_store(
    chunks: List, 
    embedding_function,
    persist_directory: Path = settings.DB_DIR, 
    force: bool = False
):
    """Create vector store with provided embeddings."""
    
    if persist_directory.exists():
        if force:
            console.print(f"[yellow]Removing existing DB...[/yellow]")
            shutil.rmtree(persist_directory)
        else:
            console.print(f"[yellow]DB exists. Use --force to rebuild.[/yellow]")
            return None

    console.print(f"[bold]Creating vector store...[/bold]")
    start_time = time.time()
    
    try:
        temp_dir = persist_directory.with_suffix('.tmp')
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        
        with Progress(SpinnerColumn(), TextColumn("{task.description}")) as progress:
            progress.add_task(f"Embedding {len(chunks)} chunks...")
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_function,
                persist_directory=str(temp_dir),
                collection_name="pdf_qa_collection"
            )
        
        temp_dir.rename(persist_directory)
        elapsed = time.time() - start_time
        console.print(f"[green]✓ Vector store created in {elapsed:.2f}s[/green]")
        return vectorstore
        
    except Exception as e:
        console.print(f"[red]✗ Failed: {e}[/red]")
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

def ingest_pipeline(force: bool = False):
    """Run full ingestion with shared embedding model."""
    console.rule("[bold blue]Starting Ingestion[/bold blue]")
    
    try:
        # Initialize embeddings once
        console.print(f"[bold]Loading {settings.EMBEDDING_MODEL}...[/bold]")
        embedding_function = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
        
        docs = load_documents()
        if not docs:
            return
        
        chunks = chunk_documents(docs, embedding_function)
        create_vector_store(chunks, embedding_function, force=force)
        
        console.rule("[bold green]✓ Ingestion Complete[/bold green]")
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Pipeline failed: {e}[/red]")
        raise