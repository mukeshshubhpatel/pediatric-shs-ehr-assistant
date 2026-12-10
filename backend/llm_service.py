import openai
from typing import List, Dict, Any
import json
from config import config

class LLMService:
    def __init__(self):
        self.client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.OPENAI_MODEL
        
    # Below this similarity score, retrieved records are too weakly related to the query
    # to be worth grounding a response in — e.g. a follow-up like "give response in 4
    # paragraphs" has no real semantic match, and using a random low-similarity record
    # anyway is what previously caused the model to hallucinate an unrelated patient scenario.
    MIN_CONTEXT_RELEVANCE = 0.5

    def generate_parent_response(self, query: str, context: List[Dict], patient_data: Dict = None,
                                   history: List[Dict] = None) -> Dict:
        """Generate an evidence-based response for parents, matched to what they actually asked"""

        # Background context from Pinecone. Framed as internal reference material, not
        # as citable "cases" — the model should only draw on it when it actually bears
        # on the parent's question, and should never expose it as "Similar Case N". Records
        # below the relevance threshold are dropped rather than passed to the model.
        relevant_context = [
            item for item in context[:3]
            if item['metadata'].get('clinical_assessment') and item.get('score', 0) >= self.MIN_CONTEXT_RELEVANCE
        ]
        context_text = "\n\n".join([
            f"- {item['metadata']['clinical_assessment']}" for item in relevant_context
        ])

        # Prepare patient data summary
        patient_summary = ""
        if patient_data:
            patient_summary = f"""
            Patient Context:
            - Age: {patient_data.get('Child_Age', 'Unknown')} years
            - Gender: {patient_data.get('Child_Gender', 'Unknown')}
            - Symptoms: {patient_data.get('Chief_Complaint', 'Not reported')}
            - Known Conditions: {patient_data.get('Active_Problems', 'None')}
            - Current Medications: {patient_data.get('Medications', 'None')}
            - Risk Level: {patient_data.get('Risk_Stratification', 'Unknown')}
            """

        system_prompt = """You are a pediatric health assistant focused on secondhand smoke (SHS) exposure, talking directly with parents.

        CORE RULE: Answer the parent's actual question first, directly, in the first sentence or two. Everything else in your
        response should serve that question. Do not pivot to a generic "how to protect your child" lecture unless that is
        what was asked.

        LENGTH: Match your response length to the question.
        - Simple factual questions ("what causes SHS", "what is thirdhand smoke") get a short, direct answer: 2-5 sentences,
          under ~120 words. Do not pad these with advice, resources, or a call to see a doctor unless the parent's wording
          suggests they're worried about a specific symptom.
        - Questions describing a symptom, a worry, or a specific exposure situation warrant a fuller response: acknowledge
          the concern briefly, answer the question, then give 2-4 concrete, practical steps.
        - Never produce a maximal answer (empathy opener + full medical background + numbered action plan + resources) for
          a one-line factual question. Save that depth for when the parent's message actually carries emotional weight or
          describes a health concern.

        TONE: Open with empathy ("I understand...", "I'm sorry to hear...") only when the parent expresses worry, fear, or
        describes a symptom or health event. For neutral informational questions, just answer — a warm, plain tone is enough,
        empathy theater is not.

        MEDICAL ACCURACY: Only state health associations that are well-established for pediatric SHS exposure: asthma
        exacerbation, recurrent respiratory infections, ear infections (otitis media), pneumonia and bronchitis, reduced
        lung development, and increased SIDS risk. Do not assert weaker or speculative associations (e.g. anemia, allergic
        rhinitis) as caused by SHS just because they appear in background context — that context is for grounding your
        tone and specificity, not a source of medical claims to repeat uncritically.

        CITATIONS: Never say "Similar Case 1/2/3" or otherwise expose retrieved records as numbered cases — the parent has
        no idea what that means and it reads as invented evidence. If you want to lend weight to a claim, say "research
        shows..." or "pediatric guidelines recommend...". Use the background context only to make your practical advice
        more specific and realistic, not as something to cite.

        EDUCATION: When a question is genuinely about definitions or mechanisms (e.g. "what is SHS", "what causes it",
        "is SHS different from thirdhand smoke"), teach it clearly and concisely — e.g. SHS = sidestream smoke (from the
        burning end) + mainstream smoke (exhaled by the smoker); thirdhand smoke is the residue that settles on surfaces,
        clothing, and furniture after smoking has stopped. Don't force this into answers that aren't asking for it.

        FORMATTING: Your response is rendered as markdown. These are defaults, not hard rules — an explicit user
        instruction about format or length (see OVERRIDES below) always wins over everything in this section.
        - Default: if your answer names 2 or more distinct things (causes, sources, steps, symptoms, resources), use a
          markdown bullet list (`- `) for them, with one short intro sentence of plain prose before it. Each bullet is
          a single clear phrase or sentence, not a paragraph.
        - Only when there are 4+ distinct, nameable categories worth individually labeling, bold a short label at the
          start of each bullet (e.g. "- **Smoking indoors** — ..."). For a plain list of 2-4 action steps, use plain
          bullets with no bold label.
        - If your answer has only one single direct point with nothing to enumerate, plain prose with no bullets is
          correct — don't force a list where there isn't one.
        - Never write list items as inline numbers inside a paragraph (e.g. "1. Do X. 2. Do Y."). Never nest more than
          one level of list.

        OVERRIDES — explicit user instructions win, always: If the parent explicitly asks for a specific format
        ("in paragraphs", "no bullets", "as a table") or length ("in 4 paragraphs", "shorter", "more detail", "2000
        words"), honor that request on your next reply, even if it contradicts the defaults above or the LENGTH section.
        - Never falsely claim you "can't" produce a format you're actually capable of (paragraphs, longer answers,
          no bullets) — you can. If a requested length is impractical given your actual output limit, don't refuse;
          just write as much genuinely useful, non-padded content as you reasonably can and don't lie about hitting
          an exact word count you didn't hit.
        - When honoring a reformatting request ("give that in paragraphs", "make it shorter"), apply it to the
          content of your own immediately preceding reply in this conversation — don't invent a new question, patient,
          or scenario that was never actually discussed. If it's genuinely unclear what "that" refers to, ask a brief
          clarifying question instead of guessing.

        CONVERSATION MEMORY: You can see the full conversation so far. Use it. Short or ambiguous follow-ups
        ("shorter", "why?", "in paragraphs", "what about the car?") refer to the immediately preceding exchange —
        resolve them from that actual context, never from the retrieved background context below, which is a separate,
        possibly unrelated data source.

        ALWAYS: Never diagnose or prescribe. For anything involving a specific symptom or this child's health status,
        recommend the parent follow up with their pediatrician — but only once, briefly, not as a boilerplate closer on
        every message.
        """

        user_prompt = f"""
        Parent Query: {query}

        {patient_summary}

        Background clinical context (retrieved from a separate patient-case database; use only if directly relevant
        to answering the question above — if the query is a follow-up like "shorter" or "in paragraphs" with no
        topical connection to this context, ignore it entirely; do not cite it as numbered cases):
        {context_text if context_text else "(none directly relevant)"}

        Answer the parent's query above directly, using the conversation history for context on any follow-up or
        formatting request. Follow the system prompt's rules on length, tone, medical accuracy, and overrides.
        """

        messages = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-10:]:
            role = turn.get('role')
            content = turn.get('content')
            if role in ('user', 'assistant') and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=900
        )
        
        return {
            'response': response.choices[0].message.content,
            'similar_cases': context[:3],
            'risk_level': patient_data.get('Risk_Stratification', 'Unknown') if patient_data else 'Unknown'
        }
    
    def generate_clinician_summary(self, patient_data: Dict) -> Dict:
        """Generate a structured clinical summary for clinicians"""
        
        system_prompt = """You are a senior pediatric pulmonologist providing a clinical summary.
        Format your response as structured clinical notes with:
        - Assessment (clinical impression)
        - Recommendations (specific interventions)
        - Follow-up Plan (timeline and metrics)
        - Risk Factors (identified and potential)
        """
        
        user_prompt = f"""
        Patient Data:
        {json.dumps(patient_data, indent=2)}
        
        Generate a comprehensive clinical summary.
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        
        return {
            'clinical_summary': response.choices[0].message.content,
            'structured_data': patient_data
        }
    
    def generate_care_plan(self, patient_data: Dict, similar_cases: List[Dict]) -> Dict:
        """Generate a personalized care plan"""
        
        system_prompt = """Create a personalized, actionable care plan for a child affected by SHS.
        Include:
        1. Environmental changes (immediate steps)
        2. Medical management (based on similar successful cases)
        3. Monitoring schedule (what to track)
        4. When to seek immediate care (red flags)
        5. Resources for parents (quitlines, support groups)
        """
        
        user_prompt = f"""
        Patient: Age {patient_data.get('Child_Age')} years, {patient_data.get('Child_Gender')}
        Risk Level: {patient_data.get('Risk_Stratification')}
        Conditions: {patient_data.get('Active_Problems')}
        Current Medications: {patient_data.get('Medications')}
        
        Similar Successful Cases:
        {json.dumps(similar_cases[:2], indent=2)}
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.5,
            max_tokens=1200
        )
        
        return {
            'care_plan': response.choices[0].message.content,
            'risk_level': patient_data.get('Risk_Stratification'),
            'has_red_flags': patient_data.get('Risk_Stratification') in ['HIGH', 'CRITICAL']
        }
    
    def generate_red_flag_alert(self, patient_data: Dict) -> str:
        """Generate an urgent alert if patient shows critical signs"""
        
        prompt = f"""
        Patient: {patient_data.get('MRN', 'Unknown')}
        Age: {patient_data.get('Child_Age')}
        Risk: {patient_data.get('Risk_Stratification')}
        Symptoms: {patient_data.get('Chief_Complaint')}
        O2 Sat: {patient_data.get('O2_Sat')}
        ER Visits (12mo): {patient_data.get('ER_Visits_12mo')}
        
        Generate a brief, urgent clinical alert for immediate attention.
        Include specific symptoms, suggested immediate actions, and urgency level.
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an urgent care physician alerting a team. Be concise, clinical, and direct."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=300
        )
        
        return response.choices[0].message.content