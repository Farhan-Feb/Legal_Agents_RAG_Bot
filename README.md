## Current LangGraph Workflow Logic 🧠

The core of this system is the DutchLegalAgents class, which uses LangGraph to orchestrate the interactions between the agents. The workflow is a state machine defined by nodes and edges that dictate the flow of information.

**State Management:** The workflow starts with a LegalDebateState object. This TypedDict acts as a shared memory, storing all relevant information throughout the entire process, including the user's input, retrieved documents, and the arguments from each debate round.

**Entry Point:** The workflow's entry point is the retrieve_context node.

**_retrieve_context_node:** This function takes the case_input from the state, uses the RAG system to retrieve relevant legal documents from the FAISS database, and then updates the retrieved_context in the shared state. This step is crucial for grounding the subsequent arguments in factual and legal data.

**Debate Loop:** After retrieving the context, the workflow enters a loop between the plaintiff and defense attorneys.

**_plaintiff_argument_node:** This node is executed first. It retrieves the latest defense argument from the state, combines it with the retrieved legal context, and prompts the plaintiff_model to generate a new argument. The new argument and the incremented round number are then saved back to the state.

**_defense_argument_node:** The control then passes to this node. It follows a similar process, but it uses the latest plaintiff argument from the state to craft a counter-argument with the defense_model. The new defense argument is also saved to the state.

**Conditional Edge:** After the defense attorney makes their argument, the _should_continue_debate function is called. This is a conditional edge that checks if the maximum number of rounds (max_rounds) has been reached.

If state["current_round"] < state["max_rounds"], the function returns "continue", and the workflow loops back to the plaintiff_argument node for the next round of debate.

If the condition is met, the function returns "finish", and the workflow proceeds to the judge_decision node.

**Final Decision:**

**_judge_decision_node:** The judge node is the final step. It compiles all arguments from both sides that are stored in the state, along with the initial retrieved context. It then prompts the judge_model to analyze the debate, provide a reasoned verdict, and assign a confidence score. The final verdict, reasoning, and winner are all parsed and stored in the state before the workflow ends (END).

## How Memory is Handled Across Agents 💾
The memory in this system is handled explicitly through the LegalDebateState object. This object acts as a centralized, persistent memory store that is passed between all the nodes (agents) in the LangGraph workflow.

**Shared State:** All agents—the plaintiff, defense, and judge—have access to the same shared state dictionary.

**Information Persistence:** When a node completes its task (e.g., the plaintiff generates an argument), it updates the state dictionary with new information. This new information, such as plaintiff_arguments, is then available to the next node in the graph (e.g., the defense attorney).

**Sequential Memory:** The plaintiff_arguments and defense_arguments lists in the state serve as a a running transcript of the debate. By appending new arguments to these lists, each subsequent agent has access to the full history of the debate.

**Contextual Grounding:** The retrieved_context is added to the state at the beginning and is available to all agents throughout the process, ensuring that every argument and the final verdict are grounded in the same set of legal documents.

This state-based approach allows for a structured and traceable flow of information, making it easy to see how each agent's decision-making is influenced by the current state of the debate and the available context.


## Confidence score

 The confidence score's value is determined by the LLM's own internal "self-evaluation" of how certain it is about the verdict it provided, based on the arguments and retrieved context it analyzed.



## OBSERVATION

**CONTEXT WINDOW PROBLEM**
As the debate progresses and the plaintiff_arguments and defense_arguments lists grow with each round, the size of the shared LegalDebateState object will increase. This can lead to a significant problem known as "context window overflow" or "context length limit." 
Here's how the context window issue applies to the code:

**Cumulative Arguments:** In each debate round, the entire history of arguments is passed to the LLM. The prompts for both the plaintiff and defense attorneys explicitly include VORIGE ARGUMENTEN VERWEERDER and LAATSTE ARGUMENT EISERS ADVOCAAT respectively, which are drawn from the ever-growing lists in the state.

**Judge's Dilemma:** The judge's final prompt includes ALLE ARGUMENTEN VAN HET DEBAT, which contains the complete transcript of the entire debate. For a large number of rounds, this could be a very long string of text.

**LLM Limitations:** All LLMs, including those from Groq, have a maximum input size they can handle. If the total length of the prompt (including the system prompt, retrieved context, and all past arguments) exceeds this limit, the API call will fail with a 400 Bad Request error, or the LLM may simply truncate the input, leading to a loss of information.

## SOLUTIONS
**Dynamic Context Retrieval:** The current approach retrieves the context only once at the beginning. You could modify the retrieve_context node to run before each agent's turn. The query for the retrieval could be the combination of the original case_input and the most recent argument from the opposing side. This ensures that the most relevant documents are always being considered for the current point of contention.