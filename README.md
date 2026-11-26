WARD FUND ALLOCATOR

Budget-constrained, fairness-aware repair planning for city wards. Citizen complaints are scored for urgency, NSGA-III generates Pareto-optimal repair plans, and a retrieval-augmented explainer answers "why" questions with cited sources.

Built by Tazayun Shakeel and Apeksha for the Tutedude Hackathon.

Live demo: https://wardwise-fund-allocator.onrender.com
Source code: https://github.com/tazayun-ai/wardwise-fund-allocator
Officer login: /officer/login (demo password: 12345678)
Full report: docs/Project_Report.docx

PROBLEM STATEMENT

Repair requests exceed the available budget. In the sample data (20 wards, 219 problems), fixing every problem costs ₹1.77 crore against a budget of ₹53 lakh. Greedy allocation rules ignore fairness between wards and are difficult to justify to the public.

APPROACH

2.1 Intake
A public Flask form, requiring no login and collecting no personal information, stores complaints in SQLite. Officers approve or reject each complaint, and similar complaints are grouped together.

2.2 Data cleaning
A scikit-learn pipeline imputes missing values and drops unusable rows. Custom problems and wards CSV files are also accepted.

2.3 Urgency score (0 to 100)
The score is a weighted sum of danger, number of people affected, days waiting and ward poverty. The default weights are 40, 30, 20 and 10 respectively, and officers can adjust them.

2.4 Optimization
NSGA-III is run twice under a budget constraint and the results are merged. The objectives are:

Maximize the number of people helped
Maximize the danger removed
Minimize unfairness, defined as the gap between the best-served and worst-served ward

Three plans are selected from the Pareto set: Most people, Fairest and Balanced.

2.5 Explainer (RAG)
Documents are split using recursive chunking (2000 characters with 200 overlap). Retrieval is hybrid, combining a SQLite keyword index with a Chroma vector index, and returns the top 4 chunks. A local Ollama model generates the answer with file and chunk citations. If Ollama is unavailable, the system falls back to keyword search.

2.6 Automation (n8n)

A webhook accepts complaints from trusted sources.
A Telegram or Gmail alert is sent when the urgency score is 70 or higher.
A daily digest at 9 am lists the least-covered wards.
RESULTS

Sample data with a budget of ₹53 lakh:

Plan	Fixed	People helped	Danger removed	Unfairness
Most people	108	3,45,100	291	0.34
Fairest	103	2,97,535	280	0.10
Balanced	111	3,41,737	300	0.25

The Balanced plan reaches about 99% of the maximum people helped with about 26% lower unfairness. At a budget of ₹50 lakh, the NSGA-III plans dominated the greedy baselines (highest urgency first, cheapest first, best urgency per rupee) on the trade-off between people helped and fairness.

TECHNOLOGY STACK

Python, Flask, SQLite, scikit-learn, NSGA-III, Chroma, Ollama, n8n, Telegram and Gmail, HTML/CSS/JavaScript, Render

RUNNING LOCALLY
bash
git clone https://github.com/tazayun-ai/wardwise-fund-allocator.git
cd wardwise-fund-allocator
pip install -r requirements.txt
python app.py

To enable LLM-written explanations, start Ollama separately with ollama serve.

FUTURE WORK
Integration of real municipal and GIS data
Learned urgency weights
Photo and location upload
Repair scheduling with crew constraints
Multilingual support

## Authors

Tazayun Shakeel ([GitHub](https://github.com/tazayun-ai)) and Apeksha
