\# AI Data Analyst Assistant



An AI-powered business analytics platform that transforms uploaded business datasets into meaningful insights, interactive visualizations, forecasts, anomaly detection results, and business reports.



\## Features



\- \*\*Dataset Management:\*\* Upload and analyze CSV and Excel datasets.

\- \*\*Data Overview:\*\* Explore dataset structure, columns, data types, and summary statistics.

\- \*\*Business Analytics:\*\* Analyze revenue, profit, margins, categories, products, and regional performance.

\- \*\*AI Business Assistant:\*\* Ask natural-language questions and receive evidence-based business insights.

\- \*\*Forecasting:\*\* Generate forecasts from historical business data.

\- \*\*Anomaly Detection:\*\* Identify unusual patterns in key business metrics.

\- \*\*Business Reports:\*\* Generate downloadable PDF and Excel reports.

\- \*\*Interactive Dashboard:\*\* Explore analytics through charts, KPIs, and filters.



\## Technology Stack



\### Frontend

\- React

\- TypeScript

\- Vite

\- ECharts

\- Axios

\- React Router

\- Lucide React



\### Backend

\- Python

\- FastAPI

\- Pandas

\- NumPy

\- OpenAI API

\- OpenPyXL

\- ReportLab



\## Project Structure



```text

AI-Business-Analyst-Assistant/

├── backend/

│   ├── app/

│   │   ├── api/

│   │   ├── core/

│   │   ├── services/

│   │   └── main.py

│   ├── tests/

│   ├── .env.example

│   └── requirements.txt

├── frontend/

│   ├── src/

│   │   ├── components/

│   │   ├── layouts/

│   │   └── pages/

│   ├── package.json

│   └── vite.config.ts

├── sql/

├── .gitignore

└── README.md

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone <repository-url>

cd AI-Business-Analyst-Assistant

```



\### 2. Backend setup



```bash

cd backend

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



\### 3. Configure environment variables



Create a `.env` file inside the `backend/` directory using `.env.example` as a reference.



Configure your OpenAI API key if you want to enable generative AI responses.



\### 4. Start the backend



```bash

uvicorn app.main:app --reload

```



Backend API: http://127.0.0.1:8000



API documentation: http://127.0.0.1:8000/docs



\### 5. Frontend setup



Open another terminal:



```bash

cd frontend

npm install

npm run dev

```



Frontend: http://localhost:5173



\## Running Backend Tests



From the `backend/` directory:



```bash

python -m pytest -q

```



\## Environment Configuration



The backend supports the following environment variables:



| Variable | Description |

|---|---|

| `OPENAI\_API\_KEY` | OpenAI API key |

| `OPENAI\_MODEL` | Configured OpenAI model |

| `OPENAI\_ENABLED` | Enables or disables generative AI |



Generative AI is optional. Deterministic business analysis remains available without an API key.



\## Project Status



Core analytics, AI assistant integration, forecasting, anomaly detection, and business reporting have been implemented.



Backend regression suite: \*\*246 passing tests\*\* (December 2026).



\## License



Add an appropriate license before distributing this project publicly.



