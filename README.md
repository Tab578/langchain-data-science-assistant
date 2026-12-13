# LangChain Data Science Assistant

LLM agents that analyze a clinical dataset, query a SQL database, and answer questions from documents with retrieval-augmented generation (RAG). Built with LangChain and GPT-4.

**Author:** Trevor A. Baptiste, PhD, cancer biologist working on AI for research workflows
**Context:** Final project, *Generative AI for Natural Language Processing* program (Great Learning, 2024). The course supplied the project outline and some starter code; the prompts, analysis choices, and conclusions are my own.

## What the project does

| Agent | Tools | What it was asked to do |
|---|---|---|
| **Data-analysis agent** | pandas DataFrame + Python execution | Answer plain-language questions about the South African Heart Disease dataset (462 patients): summaries, plots with interpretation, a t-test, and classification models (logistic regression, model comparison, a neural network) |
| **SQL database agent** | SQL toolkit + `llm-math` | Inspect a SQLite schema, write SQL, and do arithmetic on query results |
| **RAG agent** | FAISS retriever + SerpAPI web search | Answer questions from a textbook chapter (chunked, embedded, and indexed), and switch to web search when the document lacks the answer |

## Selected results (original run, May 2024)

- Correctly reported dataset size (462 rows), columns, missing values (none), and summary statistics.
- Produced labeled KDE, violin, and heatmap plots with written interpretations (for example, higher obesity among people with CHD; adiposity and obesity highly correlated).
- Ran a two-sample t-test on obesity by CHD status (t = 2.16, p = 0.031).
- Logistic regression test accuracy of about 0.76; in a multi-model comparison the agent chose logistic regression; a feed-forward neural network reached about 0.72.
- The SQL agent answered schema, max-salary, and square-root questions correctly.
- The RAG agent answered document questions from the retrieved chunks and routed out-of-scope questions to web search.

## Review notes: where the agents needed a human check

Reading the agents' step-by-step reasoning shows why expert review matters when LLM agents do analysis:

1. **An ID column was used as a predictor.** The agent kept `row.names` (a record number) as a model feature. IDs carry no biological signal and can quietly distort results.
2. **Preprocessing leaked test information.** The scaler was fit on the full dataset before the train/test split. Scaling should be fit on training data only.
3. **The agent changed shared data in place.** Scaling and encoding overwrote the DataFrame, so later questions ran on transformed rather than original values.
4. **Model choice rested on one small split.** Models were compared on a single 93-patient test set with no cross-validation or confidence intervals, so the differences may not be meaningful.
5. **Statistical conclusions were overstated.** The agent ran a two-sided test for a one-sided claim, called p = 0.03 "strong evidence," and concluded obesity "increases the risk" of CHD, a causal claim that observational data cannot support.
6. **Self-reports did not always match actions.** For the violin plot, the agent produced the figure but then answered that it could not create one.
7. **Web answers are time-stamped.** Answers from web search reflect the date of the run and can go out of date.

These are the kinds of checks (data leakage, validation design, statistical framing, and consistency between what an agent says and what it did) I would build into review steps for research-facing AI tools.

## How to run

1. Use Python 3.10 (Google Colab works).
2. Install the pinned versions:

   ```bash
   pip install -r requirements.txt
   ```

3. Set your keys as environment variables (never paste keys into the notebook):

   ```bash
   export OPENAI_API_KEY="your-key"
   export SERPAPI_API_KEY="your-key"   # only needed for the web-search tool
   ```

4. Open `langchain_data_science_assistant.ipynb` and run the cells in order.

The notebook uses LangChain 0.1.0 APIs, which have since changed. LLM outputs will also vary from run to run.

## Data sources

- South African Heart Disease data, from the data repository for Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*.
- "The Abstraction: The Process" chapter of *Operating Systems: Three Easy Pieces* (Arpaci-Dusseau), used as the RAG document.
- The SQL example uses a small synthetic employee table created in the notebook.
