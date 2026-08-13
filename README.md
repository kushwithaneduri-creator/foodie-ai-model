# Foodie AI - Local Model Server

This replaces the Gemini API call in the Spring Boot backend. It's a Flask
server wrapping your existing FoodBot model (TF-IDF + Logistic Regression
intent classifier + rule-based cart/ordering flow).

## Run it

    pip install -r requirements.txt
    python app.py

Starts on http://localhost:5000

## Endpoints

- `POST /generate` - called by Spring Boot's ModelService.
  Body: `{"sessionId": "...", "message": "..."}`  -> `{"reply": "..."}`
- `POST /title` - called by Spring Boot to name a new chat session.
  Body: `{"message": "..."}` -> `{"title": "..."}`
- `POST /chat` - original direct-testing endpoint (now also session-aware
  via an optional `sessionId` in the body).
- `GET /health` - status + number of active sessions.
- `POST /reset` - clears one session's cart (`{"sessionId": "..."}`) or all
  sessions if no sessionId is given.

## What changed from your original app.py

1. **Per-session state.** `foodbot.context` used to be one dict shared by
   every caller - two people chatting at once would see each other's cart.
   Conversation state (cart, pending item, awaiting-confirmation, delivery
   address, etc.) is now stored per `sessionId` in `_session_contexts`, and
   swapped into `foodbot.context` at the start of each request. None of your
   actual chatbot logic (`chatbot_response` and everything it calls) needed
   to change - it still just reads/writes `foodbot.context`.
2. **`/generate` and `/title` routes added** to match what the Spring Boot
   side now calls instead of Gemini.

Everything else - the classifier, the CSV-driven menu, the cart/order flow -
is untouched.
