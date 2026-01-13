"""
Enhanced Narrative Consistency Checker with Pathway Vector Store
Track A Solution - Kharagpur Data Science Hackathon 2026

This version uses Pathway's vector store for sophisticated retrieval
and semantic matching of constraints.
"""

import pathway as pw
from pathway.xpacks.llm import embedders, llms
from pathway.xpacks.llm.vector_store import VectorStoreServer
import json
import os
from typing import Dict, List, Any, Tuple
import anthropic
import numpy as np
from dataclasses import dataclass

# ============================================================================
# ENHANCED CONFIGURATION
# ============================================================================

@dataclass
class EnhancedConfig:
    """Enhanced configuration with vector store settings"""
    # Model configuration
    model_name: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4000
    embedding_model: str = "mixedbread-ai/mxbai-embed-large-v1"
    
    # Processing configuration
    chunk_size: int = 2000
    overlap: int = 200
    
    # Vector store configuration
    retrieval_top_k: int = 10
    similarity_threshold: float = 0.7
    
    # Paths
    data_dir: str = "./data"
    novels_dir: str = "./data/novels"
    output_dir: str = "./output"
    index_dir: str = "./indexes"
    
    # Decision thresholds
    contradiction_threshold: float = 0.65
    confidence_threshold: float = 0.8

# ============================================================================
# PATHWAY SCHEMA WITH EMBEDDINGS
# ============================================================================

class NarrativeChunk(pw.Schema):
    """Schema for narrative chunks with embeddings"""
    story_id: str
    chunk_id: int
    text: str
    embedding: List[float]
    metadata: dict

class BackstoryClaim(pw.Schema):
    """Schema for backstory claims with embeddings"""
    story_id: str
    claim_id: int
    claim_text: str
    embedding: List[float]
    structured_data: dict

class ConstraintMatch(pw.Schema):
    """Schema for matched constraints"""
    story_id: str
    backstory_claim_id: int
    narrative_chunk_id: int
    similarity_score: float
    match_type: str  # support, contradict, neutral

# ============================================================================
# PATHWAY VECTOR STORE INTEGRATION
# ============================================================================

class PathwayVectorStore:
    """Manages narrative data using Pathway's vector store"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.embedder = embedders.SentenceTransformerEmbedder(
            model=config.embedding_model
        )
        
        # Initialize vector store
        os.makedirs(config.index_dir, exist_ok=True)
    
    def create_narrative_index(self, story_id: str, chunks: List[Dict]):
        """Create vector index for narrative chunks"""
        
        # Create Pathway table from chunks
        chunk_data = []
        for chunk in chunks:
            chunk_data.append({
                'story_id': story_id,
                'chunk_id': chunk['chunk_id'],
                'text': chunk['text'],
                'metadata': json.dumps(chunk.get('metadata', {}))
            })
        
        # Create table and add embeddings
        table = pw.debug.table_from_rows(schema=NarrativeChunk, rows=chunk_data)
        
        # Add embeddings using Pathway's embedder
        table_with_embeddings = table.select(
            **table,
            embedding=self.embedder.apply(text=pw.this.text)
        )
        
        return table_with_embeddings
    
    def retrieve_relevant_chunks(
        self, 
        query_text: str, 
        index_table,
        top_k: int = None
    ) -> List[Dict]:
        """Retrieve most relevant chunks for a query"""
        
        top_k = top_k or self.config.retrieval_top_k
        
        # Generate query embedding
        query_embedding = self.embedder.apply(text=pw.const(query_text))
        
        # Compute similarities
        similarities = index_table.select(
            **index_table,
            similarity=self._cosine_similarity(
                query_embedding,
                pw.this.embedding
            )
        )
        
        # Get top-k results
        top_results = similarities.filter(
            pw.this.similarity >= self.config.similarity_threshold
        ).sort(
            key=pw.this.similarity,
            ascending=False
        ).limit(top_k)
        
        return list(top_results)
    
    def _cosine_similarity(self, emb1, emb2):
        """Compute cosine similarity between embeddings"""
        # Note: In real Pathway, use built-in similarity functions
        # This is a placeholder for the logic
        return pw.apply(
            lambda x, y: np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)),
            emb1, emb2
        )

# ============================================================================
# ADVANCED CONSTRAINT EXTRACTOR
# ============================================================================

class AdvancedConstraintExtractor:
    """Enhanced constraint extraction with structured output"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.client = anthropic.Anthropic()
    
    def extract_structured_constraints(
        self, 
        text: str, 
        context: Dict
    ) -> List[Dict]:
        """Extract constraints with enhanced structure"""
        
        prompt = f"""Analyze this narrative segment and extract ALL hard constraints as structured data.

CONTEXT: {json.dumps(context)}

TEXT:
{text}

For each constraint, extract:
1. Entity (character/object)
2. Property being constrained
3. Value/state
4. Constraint type
5. Temporal marker (when this is true)
6. Causal dependencies (what this enables/prevents)

Output as JSON array with this structure:
[
  {{
    "entity": "Character Name",
    "property": "physical_state|skill|relationship|location|psychological",
    "value": "specific value or state",
    "constraint_type": "requirement|prohibition|enablement",
    "temporal": "when this applies",
    "dependencies": ["what this enables", "what this prevents"],
    "evidence": "quote from text",
    "confidence": 0.9
  }}
]

CRITICAL: Only extract facts that restrict future possibilities, not descriptions."""

        try:
            response = self.client.messages.create(
                model=self.config.model_name,
                max_tokens=self.config.max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            
            content = response.content[0].text
            
            # Extract and parse JSON
            import re
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                constraints = json.loads(json_match.group())
                return constraints
            
            return []
            
        except Exception as e:
            print(f"Error in extraction: {e}")
            return []
    
    def extract_causal_graph(self, backstory: str) -> Dict:
        """Extract backstory as causal graph"""
        
        prompt = f"""Convert this backstory into a causal graph of claims.

BACKSTORY:
{backstory}

Extract:
1. Initial states (physical, psychological, social)
2. Formative events and their consequences
3. Skills/knowledge and how they were acquired
4. Beliefs/motivations and their origins
5. Constraints on future behavior

Output as JSON:
{{
  "initial_states": [
    {{
      "entity": "character",
      "property": "property name",
      "value": "value",
      "source": "quote"
    }}
  ],
  "causal_chains": [
    {{
      "event": "what happened",
      "consequences": ["what this caused/enables/prevents"],
      "temporal": "when"
    }}
  ],
  "hard_constraints": [
    {{
      "constraint": "what is limited",
      "reason": "why",
      "severity": 0.0-1.0
    }}
  ]
}}"""

        try:
            response = self.client.messages.create(
                model=self.config.model_name,
                max_tokens=self.config.max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            
            content = response.content[0].text
            import re
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            
            return {}
            
        except Exception as e:
            print(f"Error extracting causal graph: {e}")
            return {}

# ============================================================================
# MULTI-STAGE CONTRADICTION DETECTOR
# ============================================================================

class MultiStageContradictionDetector:
    """Multi-stage contradiction detection with evidence scoring"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.client = anthropic.Anthropic()
    
    def detect_contradictions(
        self,
        backstory_graph: Dict,
        narrative_constraints: List[Dict],
        relevant_chunks: List[Dict]
    ) -> Tuple[bool, float, List[Dict]]:
        """Perform multi-stage contradiction detection"""
        
        # Stage 1: Direct logical contradictions
        direct_contradictions = self._find_direct_contradictions(
            backstory_graph,
            narrative_constraints
        )
        
        # Stage 2: Causal impossibilities
        causal_issues = self._find_causal_violations(
            backstory_graph,
            narrative_constraints,
            relevant_chunks
        )
        
        # Stage 3: Implicit incompatibilities
        implicit_issues = self._find_implicit_contradictions(
            backstory_graph,
            relevant_chunks
        )
        
        # Aggregate evidence
        all_issues = direct_contradictions + causal_issues + implicit_issues
        
        if not all_issues:
            return False, 0.0, []
        
        # Calculate overall contradiction score
        avg_severity = np.mean([issue['severity'] for issue in all_issues])
        max_severity = max(issue['severity'] for issue in all_issues)
        
        # Weighted score
        contradiction_score = 0.5 * avg_severity + 0.5 * max_severity
        
        is_contradiction = contradiction_score >= self.config.contradiction_threshold
        
        return is_contradiction, contradiction_score, all_issues
    
    def _find_direct_contradictions(
        self,
        backstory_graph: Dict,
        narrative_constraints: List[Dict]
    ) -> List[Dict]:
        """Find direct logical contradictions"""
        
        contradictions = []
        
        for state in backstory_graph.get('initial_states', []):
            for constraint in narrative_constraints:
                if self._entities_match(state['entity'], constraint['entity']):
                    if self._values_contradict(state['value'], constraint['value']):
                        contradictions.append({
                            'type': 'direct_contradiction',
                            'backstory_claim': state,
                            'narrative_constraint': constraint,
                            'severity': 0.9,
                            'explanation': f"Backstory claims {state['value']} but narrative requires {constraint['value']}"
                        })
        
        return contradictions
    
    def _find_causal_violations(
        self,
        backstory_graph: Dict,
        narrative_constraints: List[Dict],
        relevant_chunks: List[Dict]
    ) -> List[Dict]:
        """Find causal impossibilities"""
        
        violations = []
        
        # Use LLM for nuanced causal reasoning
        for chain in backstory_graph.get('causal_chains', []):
            relevant_constraints = [
                c for c in narrative_constraints
                if any(dep in str(c) for dep in chain.get('consequences', []))
            ]
            
            if relevant_constraints:
                # Check if consequences prevent required narrative events
                prompt = f"""Evaluate if this backstory event prevents later narrative requirements.

BACKSTORY EVENT: {chain['event']}
CONSEQUENCES: {chain['consequences']}

NARRATIVE REQUIREMENTS:
{json.dumps(relevant_constraints[:5], indent=2)}

Determine if the backstory event makes the narrative requirements impossible.
Output JSON:
{{
  "is_violation": true/false,
  "severity": 0.0-1.0,
  "explanation": "why this is/isn't a problem"
}}"""
                
                try:
                    response = self.client.messages.create(
                        model=self.config.model_name,
                        max_tokens=800,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    import re
                    content = response.content[0].text
                    json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    if json_match:
                        result = json.loads(json_match.group())
                        if result.get('is_violation') and result.get('severity', 0) > 0.5:
                            violations.append({
                                'type': 'causal_violation',
                                'backstory_claim': chain,
                                'severity': result['severity'],
                                'explanation': result['explanation']
                            })
                
                except Exception as e:
                    print(f"Error in causal analysis: {e}")
        
        return violations
    
    def _find_implicit_contradictions(
        self,
        backstory_graph: Dict,
        relevant_chunks: List[Dict]
    ) -> List[Dict]:
        """Find implicit incompatibilities"""
        
        issues = []
        
        # Check hard constraints against narrative
        for constraint in backstory_graph.get('hard_constraints', []):
            if constraint['severity'] > 0.7:
                # This is a strong constraint - check if narrative violates it
                relevant_text = " ".join([
                    chunk['text'][:500] 
                    for chunk in relevant_chunks[:3]
                ])
                
                prompt = f"""Does this narrative violate the backstory constraint?

BACKSTORY CONSTRAINT: {constraint['constraint']}
REASON: {constraint['reason']}

NARRATIVE EVIDENCE:
{relevant_text}

Output JSON:
{{
  "violates": true/false,
  "severity": 0.0-1.0,
  "explanation": "analysis"
}}"""
                
                try:
                    response = self.client.messages.create(
                        model=self.config.model_name,
                        max_tokens=600,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    import re
                    content = response.content[0].text
                    json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    if json_match:
                        result = json.loads(json_match.group())
                        if result.get('violates') and result.get('severity', 0) > 0.5:
                            issues.append({
                                'type': 'implicit_contradiction',
                                'backstory_claim': constraint,
                                'severity': result['severity'],
                                'explanation': result['explanation']
                            })
                
                except Exception as e:
                    print(f"Error in implicit check: {e}")
        
        return issues
    
    def _entities_match(self, entity1: str, entity2: str) -> bool:
        """Check if two entities refer to the same thing"""
        e1 = entity1.lower().strip()
        e2 = entity2.lower().strip()
        return e1 == e2 or e1 in e2 or e2 in e1
    
    def _values_contradict(self, val1: Any, val2: Any) -> bool:
        """Check if two values are contradictory"""
        # Simple contradiction check - can be enhanced
        v1 = str(val1).lower()
        v2 = str(val2).lower()
        
        # Check for explicit negations
        negations = [
            ('has', 'lacks'), ('present', 'absent'),
            ('alive', 'dead'), ('exists', 'missing'),
            ('true', 'false'), ('yes', 'no')
        ]
        
        for pos, neg in negations:
            if (pos in v1 and neg in v2) or (neg in v1 and pos in v2):
                return True
        
        return False

# ============================================================================
# ENHANCED MAIN PIPELINE
# ============================================================================

class EnhancedNarrativePipeline:
    """Enhanced pipeline with Pathway vector store"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.vector_store = PathwayVectorStore(config)
        self.extractor = AdvancedConstraintExtractor(config)
        self.detector = MultiStageContradictionDetector(config)
    
    def process_story(
        self,
        story_id: str,
        novel_text: str,
        backstory_text: str
    ) -> Tuple[int, str]:
        """Process story with enhanced pipeline"""
        
        print(f"\n{'='*70}")
        print(f"Processing Story: {story_id}")
        print(f"{'='*70}")
        
        # Step 1: Extract backstory causal graph
        print("\n[1/5] Extracting backstory causal graph...")
        backstory_graph = self.extractor.extract_causal_graph(backstory_text)
        print(f"  → States: {len(backstory_graph.get('initial_states', []))}")
        print(f"  → Causal chains: {len(backstory_graph.get('causal_chains', []))}")
        print(f"  → Hard constraints: {len(backstory_graph.get('hard_constraints', []))}")
        
        # Step 2: Chunk and index narrative
        print("\n[2/5] Creating narrative vector index...")
        chunks = self._chunk_novel(novel_text)
        narrative_index = self.vector_store.create_narrative_index(story_id, chunks)
        print(f"  → Indexed {len(chunks)} chunks")
        
        # Step 3: Extract narrative constraints
        print("\n[3/5] Extracting narrative constraints...")
        all_constraints = []
        for i, chunk in enumerate(chunks):
            if i % 10 == 0:
                print(f"  → Processing chunk {i}/{len(chunks)}")
            
            constraints = self.extractor.extract_structured_constraints(
                chunk['text'],
                {'chapter': chunk.get('metadata', {}).get('chapter', 'Unknown')}
            )
            all_constraints.extend(constraints)
        
        print(f"  → Extracted {len(all_constraints)} constraints")
        
        # Step 4: Retrieve relevant context for backstory claims
        print("\n[4/5] Retrieving relevant narrative context...")
        relevant_chunks = []
        
        for state in backstory_graph.get('initial_states', [])[:10]:  # Top 10 claims
            query = f"{state['property']}: {state['value']}"
            chunks = self.vector_store.retrieve_relevant_chunks(
                query,
                narrative_index,
                top_k=5
            )
            relevant_chunks.extend(chunks)
        
        print(f"  → Retrieved {len(relevant_chunks)} relevant chunks")
        
        # Step 5: Multi-stage contradiction detection
        print("\n[5/5] Detecting contradictions...")
        is_contradiction, score, issues = self.detector.detect_contradictions(
            backstory_graph,
            all_constraints,
            relevant_chunks
        )
        
        print(f"  → Contradiction score: {score:.3f}")
        print(f"  → Issues found: {len(issues)}")
        
        # Make final decision
        prediction = 0 if is_contradiction else 1
        rationale = self._build_rationale(
            prediction,
            score,
            issues,
            backstory_graph,
            all_constraints
        )
        
        print(f"\n{'='*70}")
        print(f"Prediction: {'CONTRADICTORY (0)' if prediction == 0 else 'CONSISTENT (1)'}")
        print(f"Confidence: {score if prediction == 0 else 1-score:.3f}")
        print(f"{'='*70}\n")
        
        return prediction, rationale
    
    def _chunk_novel(self, text: str) -> List[Dict]:
        """Chunk novel with metadata"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.config.chunk_size - self.config.overlap):
            chunk_words = words[i:i + self.config.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            # Extract chapter info
            import re
            chapter_match = re.search(
                r'(chapter|part|section)\s+(\d+|[ivxlcdm]+)',
                chunk_text,
                re.IGNORECASE
            )
            
            chunks.append({
                'chunk_id': len(chunks),
                'text': chunk_text,
                'metadata': {
                    'chapter': chapter_match.group() if chapter_match else f'Chunk {len(chunks)}',
                    'position': i / len(words)
                }
            })
        
        return chunks
    
    def _build_rationale(
        self,
        prediction: int,
        score: float,
        issues: List[Dict],
        backstory_graph: Dict,
        constraints: List[Dict]
    ) -> str:
        """Build comprehensive rationale"""
        
        if prediction == 1:
            return (
                f"Backstory is CONSISTENT with narrative. "
                f"Analyzed {len(backstory_graph.get('initial_states', []))} backstory claims "
                f"against {len(constraints)} narrative constraints. "
                f"No significant contradictions detected (confidence: {1-score:.2f})."
            )
        
        # Build detailed rationale for contradictions
        parts = [
            f"Backstory is CONTRADICTORY (score: {score:.2f}). ",
            f"Found {len(issues)} critical issues: "
        ]
        
        # Group issues by type
        by_type = {}
        for issue in issues:
            issue_type = issue['type']
            if issue_type not in by_type:
                by_type[issue_type] = []
            by_type[issue_type].append(issue)
        
        # Add top issues from each type
        for issue_type, type_issues in by_type.items():
            top_issue = max(type_issues, key=lambda x: x['severity'])
            parts.append(
                f"[{issue_type.upper()}] {top_issue['explanation']} "
                f"(severity: {top_issue['severity']:.2f}). "
            )
        
        return " ".join(parts)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution with enhanced pipeline"""
    import pandas as pd
    
    config = EnhancedConfig()
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Initialize pipeline
    pipeline = EnhancedNarrativePipeline(config)
    
    # Load data
    print("Loading test data...")
    test_df = pd.read_csv(os.path.join(config.data_dir, 'test.csv'))
    
    results = []
    
    for idx, row in test_df.iterrows():
        story_id = row['story_id']
        backstory = row['backstory']
        
        # Load novel
        novel_path = os.path.join(config.novels_dir, f"{story_id}.txt")
        with open(novel_path, 'r', encoding='utf-8') as f:
            novel_text = f.read()
        
        # Process
        prediction, rationale = pipeline.process_story(
            story_id,
            novel_text,
            backstory
        )
        
        results.append({
            'story_id': story_id,
            'prediction': prediction,
            'rationale': rationale
        })
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(
        os.path.join(config.output_dir, 'results.csv'),
        index=False
    )
    
    print(f"\n{'='*70}")
    print("✓ Processing complete!")
    print(f"✓ Results: {config.output_dir}/results.csv")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()