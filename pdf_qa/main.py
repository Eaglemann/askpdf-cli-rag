import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.live import Live

from typing import Generator, Dict, Any
from pdf_qa.ingest import ingest_pipeline
from pdf_qa.rag import RAGSystem
from langchain_core.messages import HumanMessage, AIMessage

# Initialize Typer app for CLI command handling
app = typer.Typer(
    name="pdf-qa",
    help="CLI tool to answer questions from research papers using RAG.",
    add_completion=False,
)
# Initialize Rich console for stdout
console = Console()

def display_stream(stream_generator: Generator[Dict[str, Any], None, None], title: str = "Assistant"):
    """
    Helper to consume a RAG stream and display it live in a Rich Panel.
    
    Args:
        stream_generator: A generator yielding dictionaries with 'answer' or 'sources'.
        title: Title of the output panel.
        
    Returns:
        tuple: (full_answer_string, sources_list)
    """
    full_response = ""
    sources = []
    
    with Live(Panel("", title=f"[bold blue]{title}[/bold blue]", border_style="blue"), console=console, refresh_per_second=4) as live:
        for chunk in stream_generator:
            if "answer" in chunk:
                full_response += chunk["answer"]
                live.update(Panel(Markdown(full_response), title=f"[bold blue]{title}[/bold blue]", border_style="blue"))
            if "sources" in chunk:
                sources = chunk["sources"]
                
    return full_response, sources

@app.command()
def ingest(
    force: bool = typer.Option(
        False, "--force", "-f", help="Force overwrite of existing index."
    )
):
    """
    Ingest PDFs from the research_papers directory into the vector store.
    
    This command runs the ingestion pipeline:
    1. Loads PDFs.
    2. Chunks the text.
    3. Creates/Updates the ChromaDB vector store.
    
    Use --force to clear the existing database and rebuild from scratch.
    """
    console.print("[bold]Initializing Ingestion...[/bold]")
    ingest_pipeline(force=force)

@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to ask."),
):
    """
    Ask a question based on the indexed documents.
    
    This command:
    1. Initializes the RAG system.
    2. Retrieves relevant context for the question.
    3. Generates an answer using the LLM.
    4. Displays the answer and source citations in the terminal.
    """
    try:
        # Initialize the RAG system
        rag = RAGSystem()
        
        # Streaming Output
        answer, sources = display_stream(rag.stream_answer(question), title="Answer")

        # Display Sources in a Table
        if sources:
            table = Table(title="Sources", show_header=True, header_style="bold magenta")
            table.add_column("File", style="cyan")
            table.add_column("Page", style="green")
            
            # Deduplicate sources
            seen = set()
            unique_sources = []
            for s in sources:
                identifier = (s.get("source"), s.get("page"))
                if identifier not in seen:
                    seen.add(identifier)
                    unique_sources.append(s)

            for s in unique_sources:
                filename = s.get("source", "Unknown").split("/")[-1]
                # Convert 0-index to 1-index for better readability
                raw_page = s.get("page", 0)
                if isinstance(raw_page, int):
                    page = str(raw_page + 1)
                else:
                    page = str(raw_page)
                table.add_row(filename, page)
            
            console.print(table)

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("[italic]Ensure Ollama is running and 'llama3' is pulled: `ollama pull llama3`[/italic]")

@app.command()
def chat():
    """
    Start an interactive chat session with memory.
    
    This command:
    1. Enters a Read-Eval-Print Loop (REPL).
    2. Maintains a history of the conversation.
    3. Uses a history-aware retriever to handle follow-up questions.
    4. Allow the user to exit cleanly with 'exit' or 'quit'.
    """
    try:
        rag = RAGSystem()
        chat_history = []
        
        console.print(Panel("Welcome to PDF Q&A Chat! Type 'exit' to quit.", title="Interactive Mode", border_style="green"))
        
        while True:
            question = typer.prompt("You")
            
            if question.lower() in ["exit", "quit", "bye"]:
                console.print("[green]Goodbye![/green]")
                break
            
            # Streaming Output
            answer, sources = display_stream(rag.stream_answer(question, chat_history), title="Assistant")
            
             
             # Display Sources in a Table
            if sources:
                table = Table(show_header=True, header_style="bold magenta", box=None)
                table.add_column("Source", style="cyan")
                table.add_column("Page", style="green")
                
                # Deduplicate sources
                seen = set()
                unique_sources = []
                for s in sources:
                    identifier = (s.get("source"), s.get("page"))
                    if identifier not in seen:
                        seen.add(identifier)
                        unique_sources.append(s)

                for s in unique_sources:
                    filename = s.get("source", "Unknown").split("/")[-1]
                    raw_page = s.get("page", 0)
                    if isinstance(raw_page, int):
                        page = str(raw_page + 1)
                    else:
                        page = str(raw_page)
                    table.add_row(filename, page)
                
                console.print(table)
            console.print("")
            
            # Update history
            chat_history.append(HumanMessage(content=question))
            chat_history.append(AIMessage(content=answer))

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")

if __name__ == "__main__":
    app()

