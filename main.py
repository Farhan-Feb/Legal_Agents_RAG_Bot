import os
import json
import asyncio
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv

# LangGraph imports
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

# LLM imports - Using requests for direct API calls
import requests

# Vector Database - FAISS (replacing ChromaDB)
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

class LegalDebateState(TypedDict):
    """State shared between all agents in the legal debate workflow."""
    case_input: str
    user_side: str  # "plaintiff" or "defense"
    case_facts: str
    retrieved_context: List[Dict]
    
    # Debate rounds
    plaintiff_arguments: List[str]
    defense_arguments: List[str]
    current_round: int
    max_rounds: int
    
    # Judge decision
    judge_reasoning: str
    final_verdict: str
    winner: str
    confidence_score: float

class DutchLegalRAGSystem:
    """Dutch Legal RAG system with FAISS for three agents."""
    
    def __init__(self):
        # Initialize embedding model
        self.embedding_model = SentenceTransformer('distiluse-base-multilingual-cased')
        self.embedding_dim = 512  # Dimension of the multilingual model
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product (cosine similarity)
        self.documents = []
        self.metadatas = []
        
        # File paths for persistence
        self.index_file = "./legal_vectordb/faiss_index.idx"
        self.docs_file = "./legal_vectordb/documents.pkl"
        self.meta_file = "./legal_vectordb/metadata.pkl"
        
        # Create directory if it doesn't exist
        os.makedirs("./legal_vectordb", exist_ok=True)
        
        # Try to load existing data
        self._load_existing_data()
        
        # Initialize Groq API settings (using direct requests)
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_base_url = "https://api.groq.com/openai/v1/chat/completions"
        
        # Model configurations - Using only working model
        self.judge_model = "deepseek-r1-distill-llama-70b"  
        self.plaintiff_model = "qwen/qwen3-32b"  # Changed from 70b 
        self.defense_model = "llama-3.1-8b-instant"    # Same as before
        # deepseek-r1-distill-llama-70b
        # qwen/qwen3-32b
        # llama-3.1-8b-instant
        
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
            
        print("✅ Groq client initialized successfully via direct requests")
        
        # Agent prompts in Dutch
        self.agent_prompts = {
            "judge": """Je bent een ervaren Nederlandse rechter. Je analyseert juridische zaken objectief en onpartijdig.
            
            Je taken:
            - Weeg argumenten van beide partijen zorgvuldig af
            - Verwijs naar relevante wetgeving en jurisprudentie
            - Geef een gebalanceerd oordeel met juridische onderbouwing
            - Bepaal welke partij het sterkste juridische argument heeft
            
            Geef altijd een neutrale, professionele analyse gebaseerd op Nederlands recht.""",
            
            "plaintiff": """Je bent een strategische advocaat voor eisende partijen in Nederland.
            
            Je doelen:
            - Maximaliseer de belangen van je cliënt
            - Gebruik jurisprudentie strategisch om je argumenten te versterken
            - Vestig aansprakelijkheid en bewijs schade
            - Weerleg defensieve argumenten effectief
            - Citeer relevante wetsartikelen en rechtspraak
            
            Wees assertief maar professioneel in het verdedigen van eisersbelangen.""",
            
            "defense": """Je bent een strategische advocaat voor verwerende partijen in Nederland.
            
            Je doelen:
            - Bescherm je cliënt tegen onterechte claims
            - Minimaliseer aansprakelijkheid en schade
            - Zoek procedurele en juridische verweren
            - Betwist de argumenten van eisende partij
            - Verwijs naar beschermende wetgeving en jurisprudentie
            
            Focus op het beschermen van verweerders tegen ongegronde vorderingen."""
        }
    
    def _call_llm(self, model_name, prompt, temperature=0.3):
        """Call Groq API via direct requests."""
        try:
            headers = {
                "Authorization": f"Bearer {self.groq_api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": 1000
            }
            
            response = requests.post(
                self.groq_base_url,
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                print(f"Groq API error: {response.status_code} - {response.text}")
                return f"API Error: {response.status_code}"
                
        except Exception as e:
            print(f"Error calling Groq API: {e}")
            return f"Error generating response: {str(e)}"
    
    def _load_existing_data(self):
        """Load existing FAISS index and documents if they exist."""
        try:
            if (os.path.exists(self.index_file) and 
                os.path.exists(self.docs_file) and 
                os.path.exists(self.meta_file)):
                
                # Load FAISS index
                self.index = faiss.read_index(self.index_file)
                
                # Load documents and metadata
                with open(self.docs_file, 'rb') as f:
                    self.documents = pickle.load(f)
                
                with open(self.meta_file, 'rb') as f:
                    self.metadatas = pickle.load(f)
                
                print(f"Loaded existing FAISS index with {len(self.documents)} documents")
            else:
                print("No existing FAISS index found, will create new one")
                
        except Exception as e:
            print(f"Error loading existing data: {e}")
            print("Starting with fresh FAISS index")
    
    def _save_data(self):
        """Save FAISS index and documents to disk."""
        try:
            # Save FAISS index
            faiss.write_index(self.index, self.index_file)
            
            # Save documents and metadata
            with open(self.docs_file, 'wb') as f:
                pickle.dump(self.documents, f)
            
            with open(self.meta_file, 'wb') as f:
                pickle.dump(self.metadatas, f)
                
            print("FAISS index and documents saved successfully")
            
        except Exception as e:
            print(f"Error saving FAISS data: {e}")
    
    def load_data_folder(self, data_folder_path: str = "./data"):
        """Load all JSON files from data folder into FAISS."""
        print("Loading Dutch legal documents into FAISS...")
        
        new_documents = []
        new_metadatas = []
        
        # Check if we already have documents loaded
        if len(self.documents) > 0:
            print(f"FAISS already has {len(self.documents)} documents loaded")
            return
        
        # Process all JSON files in data folder
        for filename in os.listdir(data_folder_path):
            if filename.endswith('.json'):
                file_path = os.path.join(data_folder_path, filename)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        legal_data = json.load(f)
                    
                    # Process different types of legal documents
                    processed_doc = self._process_legal_document(legal_data, filename)
                    
                    if processed_doc:
                        new_documents.append(processed_doc['content'])
                        new_metadatas.append(processed_doc['metadata'])
                        
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
                    continue
        
        if new_documents:
            # Generate embeddings for new documents
            print(f"Generating embeddings for {len(new_documents)} documents...")
            embeddings = self.embedding_model.encode(new_documents, convert_to_numpy=True)
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add to FAISS index
            self.index.add(embeddings.astype('float32'))
            
            # Store documents and metadata
            self.documents.extend(new_documents)
            self.metadatas.extend(new_metadatas)
            
            # Save to disk
            self._save_data()
            
            print(f"Loaded {len(new_documents)} legal documents into FAISS")
        else:
            print("No documents found to load")
    
    def _process_legal_document(self, legal_data: Dict, filename: str) -> Dict:
        """Process different types of legal documents."""
        
        # Handle court verdicts
        if 'metadata' in legal_data and 'uitspraak' in legal_data:
            return self._process_court_verdict(legal_data, filename)
        
        # Handle InView scraped data
        elif 'title' in legal_data and 'content' in legal_data:
            return self._process_inview_data(legal_data, filename)
        
        # Handle new statutory data
        elif 'metadata' in legal_data and 'toc' in legal_data:
            return self._process_statutory_data(legal_data, filename)
        
        return None
    
    def _process_court_verdict(self, court_data: Dict, filename: str) -> Dict:
        """Process court verdict JSON."""
        metadata = court_data.get('metadata', {})
        summary = court_data.get('summary', [''])[0]
        
        # Extract decision content
        content_parts = [f"GERECHTELIJKE UITSPRAAK - {filename}"]
        content_parts.append(f"Zaak: {metadata.get('identifier', 'Onbekend')}")
        content_parts.append(f"Rechtbank: {metadata.get('creator', {}).get('text', 'Onbekend')}")
        content_parts.append(f"Samenvatting: {summary}")
        
        # Add full decision text
        uitspraak = court_data.get('uitspraak', {})
        for section in uitspraak.get('sections', []):
            if section.get('title') and section.get('paragraphs'):
                content_parts.append(f"\n{section['title']}:")
                content_parts.extend(section['paragraphs'][:10])  # Limit for PoC
        
        return {
            'content': '\n'.join(content_parts),
            'metadata': {
                'source_type': 'court_verdict',
                'authority_level': 'high',
                'filename': filename,
                'court': metadata.get('creator', {}).get('text', 'Onbekend'),
                'subject': metadata.get('subject', {}).get('text', 'Onbekend')
            }
        }
    
    def _process_inview_data(self, inview_data: Dict, filename: str) -> Dict:
        """Process InView scraped data."""
        content_parts = [f"JURIDISCHE INFORMATIE - {filename}"]
        content_parts.append(f"Titel: {inview_data.get('title', 'Onbekend')}")
        content_parts.append(f"Categorie: {inview_data.get('category', 'Onbekend')}")
        content_parts.append(f"Inhoud: {inview_data.get('content', '')}")
        
        return {
            'content': '\n'.join(content_parts),
            'metadata': {
                'source_type': 'inview_scraped',
                'authority_level': 'medium',
                'filename': filename,
                'content_type': inview_data.get('content_type', 'Onbekend')
            }
        }
    
    def _process_statutory_data(self, statutory_data: Dict, filename: str) -> Dict:
        """Process statutory/legal text data."""
        metadata = statutory_data.get('metadata', {})
        content_parts = [f"WETTEKST - {filename}"]
        content_parts.append(f"Titel: {metadata.get('title', 'Onbekend')}")
        content_parts.append(f"Autoriteit: {metadata.get('authority', 'Onbekend')}")
        
        # Extract article contents from TOC
        toc = statutory_data.get('toc', [])
        for section in toc[:5]:  # Limit for PoC
            if section.get('title') and section.get('text'):
                content_parts.append(f"{section['title']}: {section['text']}")
        
        return {
            'content': '\n'.join(content_parts),
            'metadata': {
                'source_type': 'statutory',
                'authority_level': 'highest',
                'filename': filename,
                'title': metadata.get('title', 'Onbekend')
            }
        }
    
    def retrieve_relevant_docs(self, query: str, n_results: int = 3) -> List[Dict]:
        """Retrieve relevant documents for the query using FAISS."""
        try:
            if len(self.documents) == 0:
                print("No documents in FAISS index")
                return []
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(query_embedding)
            
            # Search FAISS index
            scores, indices = self.index.search(query_embedding.astype('float32'), n_results)
            
            retrieved_docs = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.documents) and score > 0.1:  # Similarity threshold
                    retrieved_docs.append({
                        'content': self.documents[idx],
                        'metadata': self.metadatas[idx],
                        'score': float(score)
                    })
            
            return retrieved_docs
            
        except Exception as e:
            print(f"Error retrieving documents with FAISS: {e}")
            return []

class DutchLegalAgents:
    """LangGraph-based Dutch legal debate system."""
    
    def __init__(self):
        self.rag_system = DutchLegalRAGSystem()
        self.workflow = self._create_workflow()
    
    def _create_workflow(self) -> StateGraph:
        """Create the LangGraph workflow for legal debate."""
        
        workflow = StateGraph(LegalDebateState)
        
        # Add nodes
        workflow.add_node("retrieve_context", self._retrieve_context_node)
        workflow.add_node("plaintiff_argument", self._plaintiff_argument_node)
        workflow.add_node("defense_argument", self._defense_argument_node)
        workflow.add_node("judge_decision", self._judge_decision_node)
        
        # Add edges
        workflow.add_edge("retrieve_context", "plaintiff_argument")
        workflow.add_edge("plaintiff_argument", "defense_argument")
        workflow.add_conditional_edges(
            "defense_argument",
            self._should_continue_debate,
            {
                "continue": "plaintiff_argument",
                "finish": "judge_decision"
            }
        )
        workflow.add_edge("judge_decision", END)
        
        # Set entry point
        workflow.set_entry_point("retrieve_context")
        
        return workflow.compile()
    
    def _retrieve_context_node(self, state: LegalDebateState) -> Dict:
        """Node to retrieve relevant legal context."""
        print("🔍 Retrieving relevant legal context...")
        
        retrieved_docs = self.rag_system.retrieve_relevant_docs(
            state["case_input"], 
            n_results=3
        )
        
        return {"retrieved_context": retrieved_docs}
    
    def _plaintiff_argument_node(self, state: LegalDebateState) -> Dict:
        """Plaintiff attorney makes an argument."""
        round_number = state['current_round'] + 1
        print(f"\n{'='*60}")
        print(f"👨‍💼 EISERS ADVOCAAT - RONDE {round_number}")
        print(f"{'='*60}")
        
        # Build context for plaintiff
        context_text = self._build_context_text(state["retrieved_context"])
        
        prompt = f"""
        {self.rag_system.agent_prompts['plaintiff']}
        
        ZAAK: {state['case_input']}
        JOUW CLIËNT: {'Eisende partij' if state['user_side'] == 'plaintiff' else 'Eisende partij (tegenpartij)'}
        
        RELEVANTE JURISPRUDENTIE:
        {context_text}
        
        VORIGE ARGUMENTEN VERWEERDER:
        {state['defense_arguments'][-1] if state['defense_arguments'] else 'Nog geen argumenten'}
        
        Geef een krachtig juridisch argument voor eisende partij. Maximaal 200 woorden.
        """
        
        response = self.rag_system._call_llm(
            self.rag_system.plaintiff_model,
            prompt,
            temperature=0.6
        )
        
        # Display the argument
        print(f"ARGUMENT:")
        print(f"{response}")
        print(f"{'='*60}")
        
        # Update state
        new_arguments = state["plaintiff_arguments"] + [response]
        
        return {
            "plaintiff_arguments": new_arguments,
            "current_round": state["current_round"] + 1
        }
    
    def _defense_argument_node(self, state: LegalDebateState) -> Dict:
        """Defense attorney makes an argument."""
        round_number = state['current_round']
        print(f"\n{'='*60}")
        print(f"🛡️ VERWEER ADVOCAAT - RONDE {round_number}")
        print(f"{'='*60}")
        
        # Build context for defense
        context_text = self._build_context_text(state["retrieved_context"])
        
        prompt = f"""
        {self.rag_system.agent_prompts['defense']}
        
        ZAAK: {state['case_input']}
        JOUW CLIËNT: {'Verwerende partij' if state['user_side'] == 'defense' else 'Verwerende partij (tegenpartij)'}
        
        RELEVANTE JURISPRUDENTIE:
        {context_text}
        
        LAATSTE ARGUMENT EISERS ADVOCAAT:
        {state['plaintiff_arguments'][-1] if state['plaintiff_arguments'] else 'Nog geen argumenten'}
        
        Geef een sterk verdedigingsargument. Weerleg eisers claims. Maximaal 200 woorden.
        """
        
        response = self.rag_system._call_llm(
            self.rag_system.defense_model,
            prompt,
            temperature=0.5
        )
        
        # Display the argument
        print(f"ARGUMENT:")
        print(f"{response}")
        print(f"{'='*60}")
        
        # Update state
        new_arguments = state["defense_arguments"] + [response]
        
        return {"defense_arguments": new_arguments}
    
    def _should_continue_debate(self, state: LegalDebateState) -> str:
        """Decide whether to continue the debate or move to judge decision."""
        if state["current_round"] >= state["max_rounds"]:
            return "finish"
        return "continue"
    
    def _judge_decision_node(self, state: LegalDebateState) -> Dict:
        """Judge makes final decision."""
        print(f"\n{'='*60}")
        print("⚖️ RECHTER BERAADSLAAGT...")
        print(f"{'='*60}")
        
        # Build context for judge
        context_text = self._build_context_text(state["retrieved_context"])
        
        # Compile all arguments
        all_arguments = ""
        for i, (p_arg, d_arg) in enumerate(zip(state["plaintiff_arguments"], state["defense_arguments"])):
            all_arguments += f"\nRonde {i+1}:\nEISERS ADVOCAAT: {p_arg}\nVERWEER ADVOCAAT: {d_arg}\n"
        
        prompt = f"""
        {self.rag_system.agent_prompts['judge']}
        
        ZAAK: {state['case_input']}
        GEBRUIKER STAAT AAN DE KANT VAN: {state['user_side']}
        
        RELEVANTE JURISPRUDENTIE:
        {context_text}
        
        ALLE ARGUMENTEN VAN HET DEBAT:
        {all_arguments}
        
        Geef je oordeel:
        1. Analyseer de juridische argumenten van beide partijen
        2. Verwijs naar relevante wetgeving en jurisprudentie  
        3. Bepaal wie de sterkste juridische positie heeft
        4. Geef een einduitspraak: EISENDE PARTIJ WINT of VERWERENDE PARTIJ WINT
        5. Geef een confidence score (0-100)
        
        Format: [JURIDISCHE ANALYSE] | UITSPRAAK: [WINNAAR] | CONFIDENCE: [SCORE]
        """
        
        response = self.rag_system._call_llm(
            self.rag_system.judge_model,
            prompt,
            temperature=0.2
        )
        
        print(f"RECHTER UITSPRAAK:")
        print(f"{response}")
        print(f"{'='*60}")
        
        # Parse decision
        parts = response.split(" | ")
        reasoning = parts[0] if len(parts) > 0 else response
        
        # Extract winner and confidence
        winner = "eisende partij"  # Default
        confidence = 75.0  # Default
        
        if len(parts) > 1:
            for part in parts[1:]:
                if "UITSPRAAK:" in part:
                    if "VERWERENDE PARTIJ WINT" in part.upper():
                        winner = "verwerende partij"
                    elif "EISENDE PARTIJ WINT" in part.upper():
                        winner = "eisende partij"
                elif "CONFIDENCE:" in part:
                    try:
                        confidence = float(part.split(":")[-1].strip())
                    except:
                        confidence = 75.0
        
        return {
            "judge_reasoning": reasoning,
            "final_verdict": response,
            "winner": winner,
            "confidence_score": confidence
        }
    
    def _build_context_text(self, retrieved_docs: List[Dict]) -> str:
        """Build context text from retrieved documents."""
        context_parts = []
        for i, doc in enumerate(retrieved_docs[:3]):  # Limit for PoC
            authority = doc['metadata'].get('authority_level', 'medium')
            source_type = doc['metadata'].get('source_type', 'unknown')
            context_parts.append(f"Bron {i+1} ({source_type}, {authority}):\n{doc['content'][:500]}...\n")
        
        return "\n".join(context_parts) if context_parts else "Geen relevante jurisprudentie gevonden."
    
    async def run_legal_debate(self, case_input: str, user_side: str, max_rounds: int = 3) -> Dict:
        """Run the complete legal debate workflow."""
        
        initial_state = LegalDebateState(
            case_input=case_input,
            user_side=user_side,
            case_facts="",
            retrieved_context=[],
            plaintiff_arguments=[],
            defense_arguments=[],
            current_round=0,
            max_rounds=max_rounds,
            judge_reasoning="",
            final_verdict="",
            winner="",
            confidence_score=0.0
        )
        
        print("🏛️ Starting Dutch Legal Debate...")
        print(f"Zaak: {case_input}")
        print(f"Gebruiker staat aan de kant van: {user_side}")
        print("=" * 60)
        
        # Run workflow
        final_state = await self.workflow.ainvoke(initial_state)
        
        return final_state

def get_user_input():
    """Get user input for side and case."""
    
    print("\n" + "="*60)
    print("🏛️ WELKOM BIJ HET NEDERLANDSE JURIDISCHE DEBAT SYSTEEM")
    print("="*60)
    
    # Get user side
    print("\n👤 STAP 1: Kies uw kant in het juridische debat:")
    print("1. Eisende partij (Plaintiff) - U bent de partij die een vordering instelt")
    print("2. Verwerende partij (Defense) - U bent de partij die zich verdedigt")
    
    while True:
        side_choice = input("\nVoer uw keuze in (1 of 2): ").strip()
        if side_choice == "1":
            user_side = "plaintiff"
            print("✅ U heeft gekozen voor: EISENDE PARTIJ")
            break
        elif side_choice == "2":
            user_side = "defense"  
            print("✅ U heeft gekozen voor: VERWERENDE PARTIJ")
            break
        else:
            print("❌ Ongeldige keuze. Voer 1 of 2 in.")
    
    # Get case input
    print(f"\n📋 STAP 2: Beschrijf uw juridische zaak:")
    print("\nVoorbeeld zaken die u kunt invoeren:")
    print("• Belastingrecht: Naheffing door Belastingdienst wegens onjuiste aangifte")
    print("• Sociale zekerheid: Betwisting van WIA/AOW besluit door UWV/SVB")  
    print("• Arbeidsrecht: Onterecht ontslag of arbeidsconflict")
    print("• Bestuursrecht: Geschil met overheidsinstantie")
    
    print(f"\nU bent de {user_side.upper()} kant. Beschrijf de zaak vanuit uw perspectief:")
    
    case_input = input("\nUw zaak: ").strip()
    
    while not case_input:
        case_input = input("❌ Voer een geldige zaakbeschrijving in: ").strip()
    
    print(f"\n✅ Zaak ontvangen: {case_input[:100]}...")
    
    return user_side, case_input

def show_sample_cases():
    """Show sample cases for inspiration."""
    print("\n📚 VOORBEELD JURIDISCHE ZAKEN:")
    print("-" * 40)
    
    sample_cases = [
        "Een ondernemer heeft jarenlang te weinig belasting betaald door onjuiste aangifte. De Belastingdienst eist nabetaling plus boetes. De ondernemer beweert goede trouw.",
        
        "Een werknemer is afgekeurd voor WIA maar betwist de beoordeling van arbeidsgeschiktheid door UWV arts. Hij wil herziening van het besluit.",
        
        "Een AOW-gerechtigde moet geld terugbetalen aan SVB wegens ten onrechte ontvangen uitkering. Hij betwist de hoogte van het af te lossen bedrag.",
        
        "Een werknemer is ontslagen wegens vermeende diefstal. Hij beweert onschuldig te zijn en eist schadevergoeding voor onterecht ontslag.",
        
        "Een bedrijf krijgt naheffing voor onroerende zaakbelasting omdat gemeente stelt dat pand verkeerd geclassificeerd is. Bedrijf betwist classificatie."
    ]
    
    for i, case in enumerate(sample_cases, 1):
        print(f"{i}. {case}\n")

def main():
    """Main function to run the Dutch legal agents PoC."""
    
    # Check for Groq API key
    if not os.getenv("GROQ_API_KEY"):
        print("❌ GROQ_API_KEY not found in environment variables!")
        print("Please create a .env file with: GROQ_API_KEY=your_groq_api_key_here")
        return
    
    # Initialize the system
    print("🚀 Initializing Dutch Legal Agents System...")
    legal_agents = DutchLegalAgents()
    
    # Load data from data folder
    legal_agents.rag_system.load_data_folder("./data")
    
    # Show sample cases for inspiration
    show_sample_cases()
    
    # Get user input
    user_side, case_input = get_user_input()
    
    print(f"\n📋 Starting Legal Debate...")
    print(f"Zaak: {case_input}")
    print(f"Uw kant: {user_side.upper()}")
    
    # Ask for number of rounds
    print(f"\n⚖️ Hoeveel rondes debate wilt u? (aanbevolen: 2-3)")
    while True:
        try:
            max_rounds = int(input("Aantal rondes (1-5): ").strip())
            if 1 <= max_rounds <= 5:
                break
            else:
                print("❌ Voer een getal tussen 1 en 5 in.")
        except ValueError:
            print("❌ Voer een geldig getal in.")
    
    # Run the debate
    try:
        result = asyncio.run(legal_agents.run_legal_debate(case_input, user_side, max_rounds))
        
        print("\n" + "="*60)
        print("🏆 FINAL RESULT:")
        print("="*60)
        print(f"Winner: {result['winner'].upper()}")
        print(f"Confidence: {result['confidence_score']}%")
        print(f"\nJudge Reasoning:\n{result['judge_reasoning']}")
        
        # Show if user's side won
        user_won = (user_side == "plaintiff" and "eisende" in result['winner']) or \
                  (user_side == "defense" and "verwerende" in result['winner'])
        
        print(f"\n🎯 USER RESULT: {'YOU WIN! 🎉' if user_won else 'YOU LOSE 😔'}")
        
        # Show debate summary
        print(f"\n📊 DEBATE SUMMARY:")
        print(f"Total rounds: {len(result['plaintiff_arguments'])}")
        print(f"Plaintiff arguments: {len(result['plaintiff_arguments'])}")
        print(f"Defense arguments: {len(result['defense_arguments'])}")
        
    except Exception as e:
        print(f"❌ Error running legal debate: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()