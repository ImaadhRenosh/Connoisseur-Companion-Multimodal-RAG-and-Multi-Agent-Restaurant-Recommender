# IBM RAG and Agentic AI Certified Project:
# Final Capstone Project of the IBM RAG and Agentic AI Specialization
# Connoisseur Companion: Multimodal RAG and Multi-Agent Restaurant Recommender

## Table of Contents
- [Overview](#overview)
- [Project Aim](#project-aim)
- [Technologies Used](#technologies-used)
- [Prerequisites](#prerequisites)
- [Installation & How to Run](#installation--how-to-run)
- [Demo](#demo)
- [Known Limitations and Next Steps](#known-limitations-and-next-steps)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

# Overview
I built Connoisseur Companion as the capstone project for the IBM RAG and Agentic AI Specialization. It is a restaurant and recipe recommender that tries to capture why someone likes a place (the vibe, the dishes, the dietary fit), not just a 1–5 star rating.

The project runs end to end across four modules:

1. **Generative AI data pipeline:** I used LLMs to turn 210 unstructured restaurant descriptions into validated JSON. A vision model then captioned 109 recipe images and the photos attached to user reviews.
2. **Multimodal RAG:** I built separate Chroma vector indexes for text (MiniLM, 384-d) and images (CLIP, 512-d), added similarity search with metadata filters, and combined both modalities with weighted late fusion.
3. **Multi-agent system:** Six specialised agents (user profile, retriever, trend analyst, food style expert, nutrition expert and recommendation expert) run in a four-phase workflow. The three analysis agents run in parallel, and a Gradio chatbot sits on top.
4. **Model Context Protocol (MCP):** The restaurant data is exposed through a FastMCP server. An MCP client handles roots and sampling, and an LLM host runs a ReAct loop over the server's tools behind a Gradio chat UI.

# Project Aim
My goal was to build each layer of a modern GenAI application myself and connect the layers: data structuring, retrieval, agent orchestration and tool access through MCP.

To achieve this, I implemented the following:

- LLM-based extraction of structured records from free text, with Pydantic schema validation and an LLM auto-repair loop for malformed JSON
- Image captioning with a vision LLM, using review text as context for user-uploaded photos
- A multimodal vector index, top-k similarity retrieval, metadata filtering and normalised score fusion across text and image results
- A multi-agent workflow with shared state, sequential and parallel phases, and test personas
- An MCP server, client and host that let an LLM discover and call restaurant tools at runtime

## Technologies Used
- **Programming Language:** Python
- **LLMs:** IBM Granite 4 H Small and Llama 4 Maverick (vision) on IBM watsonx.ai, OpenAI GPT-5 and GPT-4o-mini, Anthropic Claude (MCP sampling)
- **Embeddings:** Sentence-Transformers `all-MiniLM-L6-v2` (text), OpenAI CLIP `clip-vit-base-patch32` (images)
- **Libraries:** LangChain, Chroma, Pydantic, Gradio, FastMCP, MCP Python SDK, PyTorch, NumPy, Matplotlib, Tenacity
- **Tools:** Jupyter Notebook, IBM Skills Network Labs, Git, VS Code

## Prerequisites
- Python 3.11+
- An IBM watsonx.ai API key and project ID (Modules 1 and 4)
- An OpenAI API key (Module 3)
- An Anthropic API key (Module 4, MCP client sampling)

## Installation & How to Run
To set up and run the project locally:

1. **Clone the Repository**:
    ```sh
    git clone https://github.com/ImaadhRenosh/IBM-certified-Multimodal-RAG-and-Multi-Agent-Restaurant-Recommender-Capstone-Project.git
    cd IBM-certified-Multimodal-RAG-and-Multi-Agent-Restaurant-Recommender-Capstone-Project
    ```

2. **Install Dependencies**: Each notebook's first code cell installs its own pinned versions. The modules pin different LangChain releases, so use a separate virtual environment per module:
    ```sh
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install jupyter
    ```

3. **Set your credentials**: The notebooks were written for the IBM Skills Network lab environment, which supplies watsonx credentials automatically. To run them locally, set your own keys before running:
    ```python
    import os
    os.environ["OPENAI_API_KEY"] = "your-key"
    # For watsonx.ai, pass api_key and your own project_id to Credentials / ModelInference
    ```

4. **Run the notebooks in order**: Start with [`module-1-genai-data-pipeline`](module-1-genai-data-pipeline), then Modules 2 and 3. Modules 2 and 3 read the JSON files that Module 1 produces. Copies are in [`data/`](data), so you can start at Module 2 by copying them into the notebook's working directory.

## Demo

### Module 1, Lesson 1: Structure unstructured restaurant text with an LLM
Each of the 210 descriptions goes to Granite with a one-shot prompt. The output is validated against a Pydantic `Restaurant` schema. If validation fails, a second "JSON repair" prompt fixes it, with up to 3 attempts.

![M1L1 structure for loop](screenshots%20for%20final%20capstone%20project/M1L1_structure_for_loop.png)

### Module 1, Lesson 2: Caption recipe and review images with a vision LLM
Llama 4 Maverick captions all 109 recipe images. Review photos are captioned with the written review as context, and image downloads use exponential-backoff retries.

![M1L2 caption all recipes](screenshots%20for%20final%20capstone%20project/M1L2_caption_all_recipes.png)

### Module 1, Lesson 3: Command-line data management UI
`new_data_entry_process()` turns a new restaurant paragraph into a validated record. It strips stray markdown fences, retries JSON parsing through the repair prompt, validates with Pydantic, fills safe defaults on failure, and attaches an `itemId`.

![M1L3 new data entry process](screenshots%20for%20final%20capstone%20project/M1L3_new_data_entry_process.png)

### Module 2, Lesson 1: Build the multimodal vector index
Restaurant articles are embedded with MiniLM and food images with CLIP, then stored in two persistent Chroma collections.

![M2L1 multimodal vector index](screenshots%20for%20final%20capstone%20project/M2L1_multimodal_vector_index.png)

### Module 2, Lesson 2: Similarity retrieval with metadata filtering
This lesson covers top-k text retrieval with and without a `location` filter, plus image-to-image search over the CLIP index.

![M2L2 similarity retrieval](screenshots%20for%20final%20capstone%20project/M2L2_similarity_retrieval.png)

### Module 2, Lesson 3: Multimodal fusion and reranking
Distances become similarities (`1 - distance`). Scores are min-max normalised within each modality and combined with weights. The screenshot compares text-heavy (0.8 / 0.2) and image-heavy (0.3 / 0.7) fusion on the same query.

![M2L3 multimodal fusion results](screenshots%20for%20final%20capstone%20project/M2L3_multimodal_fusion_results.png)

### Module 3, Lesson 1: Design six specialised agents
Each agent gets a role, a goal and a backstory. The screenshot shows the Food Style Expert configuration.

![M3L1 food style expert goal](screenshots%20for%20final%20capstone%20project/M3L1_food_style_expert_goal.png)

### Module 3, Lesson 2: Orchestrate the multi-agent workflow
The workflow uses a shared 9-field state and four phases: profile, then retrieval, then trends, styles and nutrition in parallel through `ThreadPoolExecutor`, then synthesis. I tested it with a health-conscious vegan persona and an adventurous foodie persona.

![M3L2 node analyze styles](screenshots%20for%20final%20capstone%20project/M3L2_node_analyze_styles.png)

### Module 3, Lesson 3: Gradio chatbot interface
The chatbot classifies intent into five classes (restaurant, recipe, both, clarification or database), extracts preferences into JSON and formats the recommendations.

<img width="842" height="632" alt=" M3L3_preference_extraction_test" src="https://github.com/user-attachments/assets/0afd2229-3b16-46e0-8a7a-0e80f89b2ee9" />

### Module 4, Lesson 1: MCP server
The FastMCP server `Connoisseur-Server` exposes the culinary map as a resource and three tools: `get_restaurant_info`, `recommend_by_vibe` and `get_review`.

![M4L1 MCP server](screenshots%20for%20final%20capstone%20project/M4L1_Configure_Tools_Data_MCP_Server.png)

### Module 4, Lesson 2: MCP client
The client connects over stdio and discovers the server's tools and resources. It also declares filesystem roots and handles sampling requests by calling Claude on the server's behalf.

![M4L2 MCP client](screenshots%20for%20final%20capstone%20project/M4L2_Build_Test_MCP_Client.png)

### Module 4, Lesson 3: LLM-based MCP host
Granite runs a ReAct loop that picks MCP tools, calls them and answers in a Gradio chat UI.

![M4L3 MCP host](screenshots%20for%20final%20capstone%20project/M4L3_Design_LLM_MCP_Host.png)
## Known Limitations and Next Steps
These are the gaps I found while reviewing my own outputs. Each one is a concrete next step.

- **Retrieval isn't wired into the agent workflow.** In Module 3, the RAG Retriever agent asks the LLM to *simulate* the top 20 restaurants instead of querying the Chroma index from Module 2. So the final recommendations aren't grounded in the real dataset. Next step: call `fuse_rank()` inside `node_retrieve_candidates`.
- **The chatbot returns mock recommendations.** The Gradio app in Module 3 Lesson 3 uses placeholder results, and the add/update/delete actions are stubs.
- **Fusion scores mostly reflect the weights.** Article and image candidates never share an ID, so every fused score comes from one modality only. Min-max scaling also gives the top hit in each list exactly 1.0, whatever its raw similarity. In the text-heavy run, the top article's fused score is exactly 0.8, which is `w_text`. Next step: link images to restaurants so both scores can apply to the same item, and compare normalisation methods.
- **Evaluation is a checklist, not a metric.** `evaluate_recommendations()` counts outputs and prints the user's restrictions, but it never checks whether the recommendations respect them. Next step: a small labelled query set, precision@k, and a rule-based dietary-compliance check.
- **Prices disappeared in the MCP host UI.** Gradio read the `$$$$` price range as LaTeX math delimiters, so the "Pricing" line in the Module 4 Lesson 3 screenshot is blank. Next step: escape `$` or turn off LaTeX rendering in the chatbot component.
- **No code files for Module 1 Lesson 3 and Module 4.** These were written in IBM's cloud IDE (`restaurant_data_management.py`, `server.py`, `client.py`, `app.py`), and only the screenshots were kept.

## Usage
After launching the notebooks, you can:
- Convert free-text restaurant descriptions into validated JSON.
- Caption food and review images with a vision LLM.
- Search restaurants by text or image, with or without metadata filters, and tune fusion weights.
- Run the multi-agent workflow on your own user profile and inspect each agent's output.

## Contributing
Contributions are welcome! If you'd like to improve this project, please follow these steps:
1. Fork the repository.
2. Create a new branch for your feature or bug fix.
3. Commit your changes and push the branch.
4. Open a pull request detailing your changes.

## License
My own code is released under the MIT License (see [LICENSE](LICENSE)). The lab scaffolding, instructions and synthetic datasets come from IBM Skills Network and remain © IBM Corporation, used under the lab's Apache 2.0 terms.

## Acknowledgements
- IBM Skills Network and the lab authors Jianping (Mike) Ye, Zikai Dou and Tenzin Migmar.
- Thanks to the contributors of LangChain, Chroma, Sentence-Transformers, CLIP, Gradio and FastMCP.

## Contact
For any questions or suggestions, feel free to reach out:
- **Email:** imaadhrenosh@gmail.com
- **LinkedIn profile**: [LinkedIn profile](https://www.linkedin.com/in/imaadh-renosh-007aba348)
