import streamlit as st
import asyncio
import os
import json
from datetime import datetime
import time
from typing import Dict, List
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# Import your main classes (assuming main.py is in the same directory)
try:
    from main import DutchLegalAgents, LegalDebateState
except ImportError:
    st.error("❌ Could not import main.py. Make sure main.py is in the same directory.")
    st.stop()

# Set page configuration
st.set_page_config(
    page_title="🏛️ Dutch Legal Debate System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f4e79;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 30px;
    }
    
    .case-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    
    .argument-card {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        background-color: #f8f9fa;
    }
    
    .plaintiff-card {
        border-left: 5px solid #2196F3;
        background-color: #e3f2fd;
    }
    
    .defense-card {
        border-left: 5px solid #ff9800;
        background-color: #fff3e0;
    }
    
    .judge-card {
        border-left: 5px solid #4caf50;
        background-color: #e8f5e8;
    }
    
    .winner-card {
        background: linear-gradient(135deg, #4caf50 0%, #45a049 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
    }
    
    .loser-card {
        background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitLegalApp:
    """Streamlit interface for Dutch Legal Debate System."""
    
    def __init__(self):
        self.legal_agents = None
        self.debate_history = []
        
    def check_environment(self):
        """Check if required environment variables are set."""
        if not os.getenv("GROQ_API_KEY"):
            st.error("❌ GROQ_API_KEY not found!")
            st.markdown("""
            **Please set up your Groq API key:**
            1. Create a `.env` file in your project directory
            2. Add: `GROQ_API_KEY=your_groq_api_key_here`
            3. Restart the Streamlit app
            """)
            return False
        return True
    
    def initialize_system(self):
        """Initialize the legal debate system."""
        if self.legal_agents is None:
            try:
                with st.spinner("🚀 Initializing Dutch Legal Agents System..."):
                    self.legal_agents = DutchLegalAgents()
                    # Load data
                    self.legal_agents.rag_system.load_data_folder("./data")
                st.success("✅ System initialized successfully!")
                return True
            except Exception as e:
                st.error(f"❌ Error initializing system: {str(e)}")
                return False
        return True
    
    def show_sample_cases(self):
        """Display sample legal cases."""
        st.subheader("📚 Voorbeeld Juridische Zaken")
        
        sample_cases = [
            {
                "title": "Belastingrecht",
                "case": "Een ondernemer heeft jarenlang te weinig belasting betaald door onjuiste aangifte. De Belastingdienst eist nabetaling plus boetes. De ondernemer beweert goede trouw.",
                "category": "Tax Law"
            },
            {
                "title": "WIA Geschil",
                "case": "Een werknemer is afgekeurd voor WIA maar betwist de beoordeling van arbeidsgeschiktheid door UWV arts. Hij wil herziening van het besluit.",
                "category": "Social Security"
            },
            {
                "title": "AOW Terugbetaling",
                "case": "Een AOW-gerechtigde moet geld terugbetalen aan SVB wegens ten onrechte ontvangen uitkering. Hij betwist de hoogte van het af te lossen bedrag.",
                "category": "Social Security"
            },
            {
                "title": "Onterecht Ontslag",
                "case": "Een werknemer is ontslagen wegens vermeende diefstal. Hij beweert onschuldig te zijn en eist schadevergoeding voor onterecht ontslag.",
                "category": "Employment Law"
            },
            {
                "title": "Onroerende Zaakbelasting",
                "case": "Een bedrijf krijgt naheffing voor onroerende zaakbelasting omdat gemeente stelt dat pand verkeerd geclassificeerd is. Bedrijf betwist classificatie.",
                "category": "Administrative Law"
            }
        ]
        
        for i, case_info in enumerate(sample_cases):
            with st.expander(f"**{case_info['title']}** ({case_info['category']})"):
                st.write(case_info['case'])
                if st.button(f"Use this case", key=f"use_case_{i}"):
                    st.session_state.selected_case = case_info['case']
                    st.success("✅ Case selected!")
                    st.rerun()
    
    def case_input_form(self):
        """Create the case input form."""
        st.subheader("📋 Voer Uw Juridische Zaak In")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            user_side = st.radio(
                "👤 Kies uw kant in het juridische debat:",
                options=["plaintiff", "defense"],
                format_func=lambda x: "Eisende partij (Plaintiff)" if x == "plaintiff" else "Verwerende partij (Defense)",
                key="user_side"
            )
        
        with col2:
            max_rounds = st.selectbox(
                "⚖️ Aantal debat rondes:",
                options=[1, 2, 3, 4, 5],
                index=1,  # Default to 2
                key="max_rounds"
            )
        
        # Case input
        case_input = st.text_area(
            "📝 Beschrijf uw juridische zaak:",
            value=st.session_state.get('selected_case', ''),
            height=150,
            placeholder="Beschrijf de juridische zaak vanuit uw perspectief...",
            key="case_input"
        )
        
        return user_side, max_rounds, case_input
    
    def display_debate_progress(self, round_num: int, total_rounds: int):
        """Display debate progress."""
        progress = round_num / total_rounds
        st.progress(progress)
        st.info(f"🔄 Debate Ronde {round_num} van {total_rounds}")
    
    def display_argument(self, agent_type: str, round_num: int, argument: str):
        """Display an argument with proper styling."""
        
        if agent_type == "plaintiff":
            st.markdown(f"""
            <div class="argument-card plaintiff-card">
                <h4>👨‍💼 EISERS ADVOCAAT - RONDE {round_num}</h4>
                <p>{argument}</p>
            </div>
            """, unsafe_allow_html=True)
        
        elif agent_type == "defense":
            st.markdown(f"""
            <div class="argument-card defense-card">
                <h4>🛡️ VERWEER ADVOCAAT - RONDE {round_num}</h4>
                <p>{argument}</p>
            </div>
            """, unsafe_allow_html=True)
        
        elif agent_type == "judge":
            st.markdown(f"""
            <div class="argument-card judge-card">
                <h4>⚖️ RECHTER UITSPRAAK</h4>
                <p>{argument}</p>
            </div>
            """, unsafe_allow_html=True)
    
    def display_final_result(self, result: Dict, user_side: str):
        """Display the final debate result."""
        st.subheader("🏆 Finale Uitslag")
        
        # Determine if user won
        user_won = (user_side == "plaintiff" and "eisende" in result['winner']) or \
                  (user_side == "defense" and "verwerende" in result['winner'])
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            if user_won:
                st.markdown("""
                <div class="winner-card">
                    🎉 YOU WIN! 🎉<br>
                    Congratulations!
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="loser-card">
                    😔 YOU LOSE 😔<br>
                    Better luck next time!
                </div>
                """, unsafe_allow_html=True)
        
        # Result details
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.metric("Winner", result['winner'].upper())
            st.metric("Confidence Score", f"{result['confidence_score']:.1f}%")
        
        with col2:
            st.metric("Total Rounds", len(result['plaintiff_arguments']))
            st.metric("Your Side", user_side.upper())
        
        # Judge reasoning
        st.subheader("⚖️ Rechter Redenering")
        st.write(result['judge_reasoning'])
    
    def create_debate_analytics(self, result: Dict):
        """Create analytics visualizations for the debate."""
        st.subheader("📊 Debate Analytics")
        
        # Create argument length analysis
        plaintiff_lengths = [len(arg.split()) for arg in result['plaintiff_arguments']]
        defense_lengths = [len(arg.split()) for arg in result['defense_arguments']]
        
        rounds = list(range(1, len(plaintiff_lengths) + 1))
        
        # Argument length comparison
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=rounds, y=plaintiff_lengths,
            mode='lines+markers',
            name='Plaintiff Arguments',
            line=dict(color='#2196F3'),
            marker=dict(size=8)
        ))
        fig1.add_trace(go.Scatter(
            x=rounds, y=defense_lengths,
            mode='lines+markers',
            name='Defense Arguments',
            line=dict(color='#ff9800'),
            marker=dict(size=8)
        ))
        
        fig1.update_layout(
            title="Argument Length by Round (Word Count)",
            xaxis_title="Round",
            yaxis_title="Word Count",
            hovermode='x unified'
        )
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Summary statistics
            st.subheader("Statistics")
            avg_plaintiff = sum(plaintiff_lengths) / len(plaintiff_lengths)
            avg_defense = sum(defense_lengths) / len(defense_lengths)
            
            st.metric("Avg Plaintiff Words", f"{avg_plaintiff:.1f}")
            st.metric("Avg Defense Words", f"{avg_defense:.1f}")
            st.metric("Confidence Score", f"{result['confidence_score']:.1f}%")
    
    def save_debate_history(self, result: Dict, case_input: str, user_side: str):
        """Save debate to history."""
        debate_record = {
            "timestamp": datetime.now().isoformat(),
            "case": case_input[:100] + "..." if len(case_input) > 100 else case_input,
            "user_side": user_side,
            "winner": result['winner'],
            "confidence": result['confidence_score'],
            "rounds": len(result['plaintiff_arguments']),
            "user_won": (user_side == "plaintiff" and "eisende" in result['winner']) or \
                       (user_side == "defense" and "verwerende" in result['winner'])
        }
        
        self.debate_history.append(debate_record)
        
        # Keep only last 10 debates
        if len(self.debate_history) > 10:
            self.debate_history = self.debate_history[-10:]
    
    def show_debate_history(self):
        """Display debate history."""
        if not self.debate_history:
            st.info("No debate history available.")
            return
        
        st.subheader("📈 Debate History")
        
        df = pd.DataFrame(self.debate_history)
        
        # Summary stats
        col1, col2, col3 = st.columns(3)
        
        with col1:
            win_rate = (df['user_won'].sum() / len(df)) * 100
            st.metric("Win Rate", f"{win_rate:.1f}%")
        
        with col2:
            avg_confidence = df['confidence'].mean()
            st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
        
        with col3:
            total_debates = len(df)
            st.metric("Total Debates", total_debates)
        
        # History table
        display_df = df[['timestamp', 'case', 'user_side', 'winner', 'confidence', 'user_won']].copy()
        display_df['timestamp'] = pd.to_datetime(display_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        display_df['user_won'] = display_df['user_won'].map({True: '✅ Won', False: '❌ Lost'})
        
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "timestamp": "Date",
                "case": "Case Summary",
                "user_side": "Your Side",
                "winner": "Winner",
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100),
                "user_won": "Result"
            }
        )
    
    async def run_debate_async(self, case_input: str, user_side: str, max_rounds: int):
        """Run the debate asynchronously."""
        return await self.legal_agents.run_legal_debate(case_input, user_side, max_rounds)
    
    def run(self):
        """Main application runner."""
        # Header
        st.markdown('<h1 class="main-header">🏛️ Dutch Legal Debate System</h1>', unsafe_allow_html=True)
        st.markdown("**Powered by LangGraph, FAISS RAG, and Groq LLMs**")
        
        # Check environment
        if not self.check_environment():
            return
        
        # Initialize system
        if not self.initialize_system():
            return
        
        # Sidebar
        with st.sidebar:
            st.header("📋 Navigation")
            page = st.radio(
                "Choose a page:",
                ["🏛️ New Debate", "📚 Sample Cases", "📈 History", "ℹ️ System Info"]
            )
        
        if page == "🏛️ New Debate":
            # Main debate interface
            user_side, max_rounds, case_input = self.case_input_form()
            
            if st.button("🚀 Start Legal Debate", type="primary", use_container_width=True):
                if not case_input.strip():
                    st.error("❌ Please enter a case description!")
                    return
                
                # Display case summary
                st.markdown(f"""
                <div class="case-card">
                    <h3>📋 Case Summary</h3>
                    <p><strong>Your Side:</strong> {user_side.upper()}</p>
                    <p><strong>Rounds:</strong> {max_rounds}</p>
                    <p><strong>Case:</strong> {case_input}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Progress container
                progress_container = st.container()
                debate_container = st.container()
                
                try:
                    with st.spinner("⚖️ Legal debate in progress..."):
                        # Run the debate
                        result = asyncio.run(self.run_debate_async(case_input, user_side, max_rounds))
                    
                    # Display arguments
                    with debate_container:
                        st.subheader("🗣️ Debate Arguments")
                        
                        for i, (p_arg, d_arg) in enumerate(zip(result['plaintiff_arguments'], result['defense_arguments'])):
                            round_num = i + 1
                            
                            with st.expander(f"Round {round_num}", expanded=True):
                                self.display_argument("plaintiff", round_num, p_arg)
                                self.display_argument("defense", round_num, d_arg)
                        
                        # Judge decision
                        st.subheader("⚖️ Judge Decision")
                        self.display_argument("judge", 0, result['final_verdict'])
                        
                        # Final result
                        self.display_final_result(result, user_side)
                        
                        # Analytics
                        self.create_debate_analytics(result)
                        
                        # Save to history
                        self.save_debate_history(result, case_input, user_side)
                
                except Exception as e:
                    st.error(f"❌ Error during debate: {str(e)}")
        
        elif page == "📚 Sample Cases":
            self.show_sample_cases()
        
        elif page == "📈 History":
            self.show_debate_history()
        
        elif page == "ℹ️ System Info":
            st.subheader("🔧 System Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Models Used:**")
                st.write("- Judge: deepseek-r1-distill-llama-70b")
                st.write("- Plaintiff: qwen/qwen3-32b")  
                st.write("- Defense: llama-3.1-8b-instant")
                
                st.write("**RAG System:**")
                st.write("- Vector DB: FAISS")
                st.write("- Embeddings: distiluse-base-multilingual-cased")
                st.write("- Document Types: Court verdicts, Legal texts, Scraped data")
            
            with col2:
                st.write("**Workflow:**")
                st.write("- Framework: LangGraph")
                st.write("- State Management: Automatic")
                st.write("- Flow Control: Conditional edges")
                
                st.write("**Features:**")
                st.write("- Multi-agent debate simulation")
                st.write("- Dutch legal document RAG")
                st.write("- Real-time argument generation")
                st.write("- Comprehensive analytics")

# Initialize session state
if 'selected_case' not in st.session_state:
    st.session_state.selected_case = ''

def main():
    """Main Streamlit app function."""
    app = StreamlitLegalApp()
    app.run()

if __name__ == "__main__":
    main()