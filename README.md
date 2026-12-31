# Multi-Agent Negotiation and Simulation Platform

A full-stack application where multiple AI agents and human users can participate in negotiations, exchange offers, evaluate proposals, and reach an agreement.

The platform currently supports three negotiation scenarios:

1. **Project Budget Negotiation** – Allocate a project budget among different requirements and priorities.
2. **Vendor Pricing Negotiation** – Negotiate product prices and quantities between a buyer and a vendor.
3. **Job Offer Negotiation** – Simulate salary and employment-term negotiations between a candidate and an employer.

The application uses a React frontend and a FastAPI backend. The backend manages negotiation sessions, turns, offers, history, and communication with scenario-specific AI integrations.

---

## 1. What Does This Project Do?

Imagine two people negotiating the price of a laptop.

- The buyer wants to purchase the laptop at a lower price.
- The vendor wants to sell it at a profitable price.
- Both sides make offers and counteroffers.
- They can accept or reject an offer.
- The negotiation continues until an agreement is reached or the session ends.

This project simulates that process using AI agents.

The same idea is applied to project budget allocation and job offer negotiations.

### Main features

- Three different negotiation scenarios.
- Human-versus-AI practice mode.
- AI-versus-AI simulation mode.
- Offer and counteroffer handling.
- Accept and reject actions.
- Turn and round management.
- Live communication through WebSockets.
- Negotiation transcript and reports.
- Scenario-specific AI model configuration.
- Backend validation and negotiation state management.

---

## 2. Understanding the Three Scenarios

### A. Project Budget Negotiation

The goal is to distribute a limited project budget across different requirements.

For example:

A project has a budget of ₹10,00,000. Different requirements compete for the available amount.

The negotiation helps determine how the budget should be allocated based on priorities and constraints.

**AI integration:** Gemini through the shared LiteLLM/Instructor service.

### B. Vendor Pricing Negotiation

The goal is to negotiate product prices and quantities between a buyer and a vendor.

Example:

- Buyer wants 10 laptops.
- Vendor proposes a unit price.
- Buyer can make a counteroffer.
- Vendor evaluates the proposal and responds.
- The negotiation continues until an agreement or another terminal outcome.

**AI integration:** Ollama with the Qwen 2.5 3B Instruct model.

This scenario uses a local Ollama model and does not fall back to the Gemini provider.

### C. Job Offer Negotiation

The goal is to negotiate employment terms between a candidate and an employer.

Possible negotiation areas include:

- Salary
- Benefits
- Joining terms
- Other employment conditions

The candidate and HR/employer agents participate in the negotiation.

**AI integration:** Gemini-backed Job Offer agent integration.

---

## 3. How Does the Application Work?

The application follows a simple flow:

1. The user opens the React frontend.
2. The user selects a negotiation scenario.
3. The user configures the negotiation.
4. The frontend sends the session creation request to FastAPI.
5. The backend creates a negotiation session.
6. The orchestrator manages the negotiation lifecycle.
7. The appropriate scenario-specific integration generates or evaluates agent actions.
8. The backend validates the action and updates the session.
9. The frontend receives live updates through WebSockets.
10. The negotiation continues until it reaches a terminal outcome.
11. The user can view the transcript and final report.

### Simple architecture

```text
                    React Frontend
                          |
                          |
                    HTTP / WebSocket
                          |
                          v
                    FastAPI Backend
                          |
              Negotiation API / WebSocket
                          |
                          v
                   Negotiation Service
                          |
                          v
                  Orchestrator Agent
                          |
             +------------+------------+
             |            |            |
             v            v            v
          Project       Vendor       Job Offer
          Budget        Pricing       Integration
          Integration   Integration
             |            |            |
             v            v            v
           Gemini       Ollama        Gemini
                       (Qwen)
                          |
                          v
                  Session State Manager
                          |
              +-----------+-----------+
              |           |           |
              v           v           v
          Turn Manager History     Reports /
                       Manager     Transcript
```

**Important:** The orchestrator coordinates the negotiation. It does not automatically perform every scenario's AI reasoning or evaluation itself. Those responsibilities belong to the relevant scenario-specific integrations.

---

## 4. Understanding the Orchestrator

The orchestrator is the central component responsible for managing the negotiation process.

Think of it as the coordinator of the entire negotiation.

It manages:

- Creating and initializing negotiation sessions.
- Assigning participants.
- Identifying whose turn it is.
- Checking whether a participant is allowed to act.
- Validating and recording actions.
- Updating the current offer.
- Moving the negotiation to the next turn.
- Detecting terminal outcomes.
- Maintaining negotiation history.

The orchestrator works with supporting managers.

### State Manager

File: `backend/app/orchestrator/state_manager.py`

Responsible for storing and retrieving negotiation session state.

A session contains information such as:

- Session ID
- Scenario
- Negotiation mode
- Participants
- Current round
- Maximum rounds
- Current offer
- Negotiation status
- History

### Turn Manager

File: `backend/app/orchestrator/turn_manager.py`

Responsible for:

- Tracking the current participant.
- Moving to the next participant.
- Managing round progression.
- Maintaining turn order.

### History Manager

File: `backend/app/orchestrator/history_manager.py`

Responsible for recording negotiation events, including:

- Round number
- Agent ID
- Action
- Offer details
- Message
- Timestamp

These components work together to maintain a consistent negotiation lifecycle.

---

## 5. Negotiation Modes

The application supports two modes.

### Practice Mode

In practice mode:

- A human user participates in the negotiation.
- The other participant or participants are AI agents.
- The user submits offers, counteroffers, accepts, or rejects.
- The AI responds through the relevant configured integration.

This mode helps users practice negotiation.

### Simulation Mode

In simulation mode:

- The participants are AI agents.
- Agents exchange proposals and responses.
- The backend manages turns and negotiation progress.
- The simulation continues until an outcome is reached.

---

## 6. Negotiation Actions and Outcomes

### Supported actions

| Action | Meaning |
|---|---|
| Offer | Submit a new proposal |
| Counteroffer | Respond with modified terms |
| Accept | Accept an existing offer |
| Reject | Reject an offer |

The frontend and backend adapt their action formats where necessary.

### Possible outcomes

| Outcome | Meaning |
|---|---|
| Agreement | Participants reach an agreement |
| Rejected | The negotiation ends after rejection |
| Deadlock | The negotiation ends without an agreement |

A rejected or deadlocked negotiation must not be reported as an agreement.

---

## 7. AI Model Configuration

Each scenario has its own model configuration.

This prevents one scenario from accidentally using another scenario's model or fallback configuration.

| Scenario | Provider | Model |
|---|---|---|
| Project Budget | Gemini | `gemini/gemini-3.8-flash` |
| Vendor Pricing | Ollama | `ollama_chat/qwen2.5:3b-instruct` |
| Job Offer | Gemini | `gemini/gemini-3.5-flash-lite` |

Model settings are configured through environment variables.

### Why are the models separated?

Each scenario has different requirements.

- Project Budget uses Gemini through LiteLLM and Instructor.
- Vendor Pricing uses a locally running Ollama model.
- Job Offer uses its Gemini-backed integration.

Fallback models are scenario-specific. A missing scenario model must not silently fall back to another scenario's provider.

---

## 8. Technology Stack

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS
- Axios
- WebSockets

### Backend

- Python
- FastAPI
- Pydantic
- Uvicorn
- Pytest

### AI and Model Integration

- Google Gemini
- Ollama
- Qwen 2.5 3B Instruct
- LiteLLM
- Instructor
- LangChain integration for Job Offer

---

## 9. Project Folder Structure

```text
multi-agent-negotiation-and-simulation/
│
├── backend/
│   │
│   ├── app/
│   │   │
│   │   ├── integrations/
│   │   │   ├── agents.py
│   │   │   ├── budget_adapter.py
│   │   │   ├── configure.py
│   │   │   └── llm_agent.py
│   │   │
│   │   ├── job_offer/
│   │   │   ├── candidate_agent.py
│   │   │   ├── evaluation_agent.py
│   │   │   ├── hr_agent.py
│   │   │   └── config.py
│   │   │
│   │   ├── orchestrator/
│   │   │   ├── agent.py
│   │   │   ├── state_manager.py
│   │   │   ├── turn_manager.py
│   │   │   └── history_manager.py
│   │   │
│   │   ├── routers/
│   │   │   ├── negotiation.py
│   │   │   ├── scenarios.py
│   │   │   └── websocket.py
│   │   │
│   │   ├── schemas/
│   │   │   └── negotiation.py
│   │   │
│   │   ├── services/
│   │   │   ├── negotiation_service.py
│   │   │   ├── budget_allocation_service.py
│   │   │   ├── vendor_pricing_service.py
│   │   │   └── llm.py
│   │   │
│   │   └── tests/
│   │
│   ├── main.py
│   ├── requirements.txt
│   └── .env.example
│
├── frontend-react/
│   │
│   ├── src/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── lib/
│   │   ├── pages/
│   │   └── types.ts
│   │
│   ├── package.json
│   ├── vite.config.ts
│   └── .env.example
│
├── .gitignore
└── README.md
```

### Important folders

| Folder | Responsibility |
|---|---|
| `integrations/` | Connects the orchestrator with AI agent implementations |
| `job_offer/` | Job Offer scenario-specific agents and configuration |
| `orchestrator/` | Shared negotiation lifecycle management |
| `routers/` | HTTP API and WebSocket endpoints |
| `schemas/` | Request and response validation |
| `services/` | Business logic and scenario-specific services |
| `tests/` | Backend automated tests |
| `frontend-react/src/` | User interface, pages, hooks, and API communication |

---

## 10. Backend Setup

### Step 1: Clone the repository

```powershell
git clone https://github.com/raksh18/multi-agent-negotiation-and-simulation.git

cd multi-agent-negotiation-and-simulation
```

### Step 2: Open the backend

```powershell
cd backend
```

### Step 3: Create a virtual environment

```powershell
python -m venv venv
```

### Step 4: Activate it

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 6: Configure environment variables

Create your local `.env` file using the example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the required credentials and model settings.

Do not upload your actual `.env` file to GitHub.

### Step 7: Start the backend

```powershell
python -m uvicorn main:app --reload --port 8000
```

Backend:

http://localhost:8000

Swagger API documentation:

http://localhost:8000/docs

ReDoc:

http://localhost:8000/redoc

---

## 11. Frontend Setup

Open a second terminal.

### Step 1: Navigate to the frontend

```powershell
cd frontend-react
```

### Step 2: Install dependencies

```powershell
npm install
```

### Step 3: Start the frontend

```powershell
npm run dev
```

Open the local URL displayed by Vite, usually:

http://localhost:5173

The Vite development server proxies `/api` and `/ws` requests to the backend running on port `8000`.

---

## 12. Environment Variables

The backend configuration is available in:

`backend/.env.example`

Important variables:

| Variable | Purpose |
|---|---|
| `LLM_MODEL_PROJECT_BUDGET` | Project Budget primary model |
| `LLM_FALLBACK_MODELS_PROJECT_BUDGET` | Project Budget fallback models |
| `LLM_MODEL_VENDOR` | Vendor Pricing primary model |
| `LLM_FALLBACK_MODELS_VENDOR` | Vendor Pricing fallback models |
| `LLM_MODEL_JOB_OFFER` | Job Offer model |
| `GEMINI_API_KEY` | Gemini API authentication |
| `OLLAMA_API_BASE` | Optional Ollama server URL |
| `LLM_MAX_ATTEMPTS` | Maximum LLM attempts |
| `FRONTEND_CORS_ORIGINS` | Allowed frontend origins |

Vendor Pricing requires Ollama to be installed and its configured model to be available locally.

The frontend configuration is available in:

`frontend-react/.env.example`

| Variable | Purpose |
|---|---|
| `VITE_API_URL` | Optional backend API URL |
| `VITE_WS_URL` | Optional backend WebSocket URL |

For local development, these frontend variables can remain empty because Vite handles the proxy configuration.

---

## 13. API Endpoints

The backend exposes APIs for managing negotiation sessions and scenarios.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/scenarios` | Get available scenarios |
| GET | `/api/scenarios/{scenario_id}` | Get scenario details |
| POST | `/api/negotiations` | Create a negotiation session |
| GET | `/api/negotiations` | List negotiation sessions |
| GET | `/api/negotiations/{session_id}` | Get session details |
| GET | `/api/negotiations/{session_id}/transcript` | Get negotiation transcript |
| GET | `/api/negotiations/{session_id}/report` | Get negotiation report |
| GET | `/api/negotiations/{session_id}/current-turn` | Get current turn information |
| POST | `/api/negotiations/{session_id}/turn` | Submit a negotiation action |

The backend also supports a WebSocket connection:

```text
/ws/negotiations/{session_id}
```

### Why WebSockets?

Normal HTTP requests are used for operations such as creating sessions and retrieving reports.

WebSockets are used for real-time negotiation updates.

They allow the frontend to receive:

- New negotiation turns
- Agent responses
- Session updates
- Errors
- Reconnection and replay events

---

## 14. Running Backend Tests

The backend uses pytest.

From the backend directory:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the complete test suite:

```powershell
python -m pytest -v --tb=short
```

Run a particular test file:

```powershell
python -m pytest app/tests/test_orchestrator.py -v
```

Run Python compilation checks:

```powershell
python -m compileall -q .
```

---

## 15. Frontend Validation

From the frontend directory:

```powershell
npm run build
```

This checks the frontend TypeScript and creates a production build.

---

## 16. Important Implementation Details and Limitations

### Session storage

Negotiation sessions are currently stored in process-local memory.

This means:

- Sessions are not permanently stored in a database.
- Restarting the backend loses in-memory sessions.
- Multiple backend worker processes do not share session state.

### Authentication

The current backend does not provide a complete authentication and authorization layer.

Session IDs act as access handles, so additional access controls are required before deploying the application for untrusted or multi-user use.

### AI provider configuration

Each scenario must have its required provider configuration.

If a required AI integration is unavailable or incorrectly configured, the application should report an error instead of pretending that an AI response was generated.

### Testing

Automated tests verify the implemented backend behavior, including orchestration, validation, session handling, model routing, and WebSocket behavior.

Passing automated tests does not automatically guarantee that every external AI provider, API credential, or live model integration is configured correctly.

---

## 17. How Team Members Can Understand the Codebase

If you are new to this project, follow this order:

1. Start with `backend/main.py` to understand how the FastAPI application is created.
2. Read `backend/app/routers/negotiation.py` to understand the API endpoints.
3. Read `backend/app/services/negotiation_service.py` to understand how API requests reach the business logic.
4. Read `backend/app/orchestrator/agent.py` to understand how the negotiation lifecycle is coordinated.
5. Study `state_manager.py`, `turn_manager.py`, and `history_manager.py` to understand session state, turns, and history.
6. Explore `backend/app/integrations/` to understand how scenario agents connect with the orchestrator.
7. Explore `backend/app/job_offer/` and the scenario-specific services to understand the AI integrations.
8. Finally, explore `frontend-react/src/` to understand how the user interface communicates with the backend.

This order helps you understand the shared backend before studying individual scenarios.

---

## 18. Project Goal

The main goal of this project is to build a modular multi-agent negotiation platform.

Instead of implementing negotiation logic separately for every scenario, the application uses a shared orchestration layer to manage sessions, turns, actions, and outcomes.

Scenario-specific integrations handle the behavior required by each negotiation domain.

This makes it easier to add new negotiation scenarios without rebuilding the entire backend.

**The key idea: One shared negotiation engine, multiple negotiation scenarios, and scenario-specific AI integrations.**


## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.
