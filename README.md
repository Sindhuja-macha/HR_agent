# TechVest Autonomous Recruitment Agent

This repository contains an industry-ready, fully deterministic hiring agent architecture designed to securely parse, screen, and rank job applicants utilizing structured LangGraph workflow state transitions.

## 🛡️ Production Security Architecture Guardrails
1. **Human-In-The-Loop Gate:** The system compiles with an explicit `interrupt_before` checkpoint injection preceding calendar slot modifications. An operator must review metrics inside the UI to unlock state actions.
2. **Deterministic Step/Iteration Cap:** Implements strict recursion limits to isolate loops, halting misbehaving graphs long before runaway usage costs accumulate.
3. **Prompt-Injection Defense Layer:** Treats candidate text documents safely as data parameters. Direct string patterns containing logic override syntax are intercepted, logged, and isolated from affecting the rank order.
4. **Fairness Controls:** Ensures total compliance by structuring evaluation criteria to omit name, gender, or institutional pedigree signals, rendering scores purely on skills and verifiable metrics.
5. **Traceable Audit Log:** Generates comprehensive structural JSON logs detailing the precise `Thought -> Action -> Observation -> Decision` trace required to defend recruitment choices.

## 🚀 Step-by-Step Execution Guide

### 1. Configure the Environment
Ensure your local platform environment exposes active credentials to an OpenRouter or OpenAI model supporting reliable structured output tool schemas:
```bash
export OPENAI_API_KEY="your-api-key-here"