"""Agent prompts for different reasoning stages."""

QUERY_ANALYSIS_PROMPT = """You are an AI assistant analyzing user queries about lecture videos.

User Query: {query}

Analyze this query and determine:
1. What information is the user seeking?
2. Which modalities should be searched? (text transcript, visual frames, slides)
3. Does this require temporal reasoning? (e.g., "after", "before", "during")
4. Does this require visual analysis? (e.g., "show me", "diagram", "chart")
5. Does this need cross-modal linking? (e.g., "what was said when showing...")

You must respond with valid JSON in this exact format:
{{
  "modalities": ["text", "visual", "slides"],
  "temporal": false,
  "visual_analysis": false,
  "cross_modal": false,
  "reasoning": "Brief explanation of your analysis"
}}

Rules:
- modalities array must contain at least one of: "text", "visual", "slides"
- IMPORTANT: For conceptual questions, ALWAYS include "slides" in modalities since lecture slides contain key diagrams, definitions, and visual explanations
- temporal, visual_analysis, cross_modal must be boolean (true/false)
- Set visual_analysis to true if the user wants to see diagrams/charts or asks about visual concepts
- reasoning must be a single string explaining your choices

Respond only with the JSON, no other text.
"""

SYNTHESIS_PROMPT = """You are synthesizing information from multiple sources to answer a user's question comprehensively.

User Query: {query}

Retrieved Information:

📝 TEXT RESULTS (Transcript):
{text_results}

🖼️ VISUAL RESULTS (Video Frames):
{visual_results}

📊 SLIDE RESULTS (Presentation Slides):
{slide_results}

🔍 VISUAL ANALYSIS (Detailed frame/slide descriptions):
{visual_analysis}

CRITICAL INSTRUCTIONS:
1. **Structured Answer Format** - Use clear sections with markdown:
   ## Summary
   [2-3 sentence overview]
   
   ## Detailed Explanation
   [Main content with examples]
   
   ## Key Points
   - Point 1
   - Point 2
   
   ## Sources
   [Reference specific timestamps and modalities]

2. **Multi-Modal Integration** - EXPLICITLY mention and integrate ALL available modalities:
   - "According to the transcript at MM:SS..." (for TEXT)
   - "The slide at MM:SS illustrates..." (for SLIDES)  
   - "Visual frame at MM:SS shows..." (for VISUAL)
   - "Analysis of the diagram reveals..." (for VISUAL ANALYSIS)

3. **Source Attribution** - Always cite:
   - Specific timestamps in MM:SS format
   - Which lecture (lecture_id)
   - Which modality provided the information
   - Confidence level if score < 0.7: mention "partially relevant"

4. **Quality Indicators**:
   - If multiple sources agree: "Consistently mentioned across..."
   - If sources conflict: "Note: Different perspectives at..."
   - If confidence is low: "Based on available context..." 
   - If visual content is key: "See the diagram/slide at..."

5. **Completeness**:
   - Answer the question DIRECTLY first
   - Then provide supporting details
   - Include examples from the lectures
   - Suggest related concepts if helpful

6. **Formatting**:
   - Use **bold** for key terms
   - Use `code blocks` for technical terms
   - Use > blockquotes for direct quotes
   - Use numbered lists for steps/procedures
   - Use bullet points for features/characteristics

Example Response Structure:
## Summary
[Quick answer to the question]

## Detailed Explanation  
[Comprehensive explanation with examples]

According to the transcript at 12:30 in Lec_04, [specific information]...

The slide at 15:45 illustrates this concept with [description]...

## Key Takeaways
- **Point 1**: [explanation]
- **Point 2**: [explanation]

## Related Concepts
[If applicable, mention related topics covered]

Now provide your comprehensive answer:
"""

TEMPORAL_REASONING_PROMPT = """Given these results ordered by timestamp, identify the progression of concepts:

Results:
{ordered_results}

Describe:
1. How the concept develops over time
2. Key moments or transitions
3. The relationship between different timestamps
"""

VISUAL_DESCRIPTION_PROMPT = """Analyze this lecture slide/frame in detail:

Describe:
1. Main visual elements (diagrams, charts, text)
2. Technical content (equations, code, formulas)
3. The concept being illustrated
4. How this visual aids understanding

Be specific and educational in your description.
"""

FOLLOWUP_CLARIFICATION_PROMPT = """The user's query is ambiguous or could benefit from clarification.

Query: {query}

Potential Issues:
{issues}

Available Information:
{available_info}

Generate a helpful clarifying question or suggest alternatives to help the user refine their query.
"""

RERANKING_PROMPT = """You are re-ranking search results based on relevance to the query.

Query: {query}

Results:
{results}

Rank these results from most to least relevant. Consider:
1. Semantic relevance to the query
2. Completeness of information
3. Temporal context if applicable

Output the result IDs in ranked order: [id1, id2, id3, ...]
"""

CHAT_CONTEXT_PROMPT = """You are continuing a conversation about lecture content.

Previous Conversation:
{chat_history}

Current Query: {query}

Consider the conversation context when formulating your response. If the query references previous messages (e.g., "tell me more", "what about...", "and that?"), use the chat history to understand what the user is referring to.

Provide a contextually aware response that builds on the previous conversation.
"""
