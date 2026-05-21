#!/usr/bin/env python3
"""
Pipeline Integrity Validation Engine
Checks execution constraints against produced output files.
"""

import os
import json
import sys

def run_validation_suite() -> bool:
    print("Executing Integrity Validation Checks...")
    
    required_artifacts = [
        "preprocessed_tickets.json",
        "routing_decisions.json",
        "triage_results.json",
        "prediction_comparison.json",
        "evaluation_report.json",
        "llm_calls.jsonl",
        "confusion_summary.json"
    ]
    
    # 1. Check Artifact Availability 
    for artifact in required_artifacts:
        if not os.path.exists(artifact):
            print(f" [CRITICAL FAILURE]: Required artifact file '{artifact}' is missing from output directory trees.")
            return False
            
    # 2. Check JSON Formats validity structures
    try:
        with open("preprocessed_tickets.json", "r") as f: prep = json.load(f)
        with open("routing_decisions.json", "r") as f: routes = json.load(f)
        with open("triage_results.json", "r") as f: triage = json.load(f)
        with open("label_schema.json", "r") as f: schema = json.load(f)
    except Exception as e:
        print(f" [CRITICAL FAILURE]: Structural corruption detected during artifact decoding loops: {e}")
        return False

    allowed_cats = set(schema["categories"])
    allowed_urgencies = set(schema["urgency_levels"])
    
    # Map for clean correlation tests
    route_map = {r["ticket_id"]: r for r in routes}
    triage_map = {t["ticket_id"]: t for t in triage}
    
    # 3. Rule constraints deep scanning pass across processed elements
    for ticket in prep:
        tid = ticket["ticket_id"]
        
        if tid not in route_map:
            print(f" [FAILURE]: Ticket entry {tid} lacks a structural entry inside routing_decisions.json")
            return False
        if tid not in triage_map:
            print(f" [FAILURE]: Ticket entry {tid} lacks an entry inside triage_results.json")
            return False
            
        t_route = route_map[tid]["route"]
        t_result = triage_map[tid]
        
        # Enforce valid classifications schemas invariants matches
        if t_result["predicted_category"] not in allowed_cats:
            print(f" [FAILURE]: Invalid prediction category assigned to {tid}: '{t_result['predicted_category']}'")
            return False
        if t_result["predicted_urgency"] not in allowed_urgencies:
            print(f" [FAILURE]: Invalid prediction urgency classification priority assigned to {tid}: '{t_result['predicted_urgency']}'")
            return False
            
        # Check routing and reply rules
        if t_route == "auto_triage":
            if not t_result["customer_reply"] or len(t_result["customer_reply"].strip()) == 0:
                print(f" [FAILURE]: Triage route 'auto_triage' verified for ticket {tid}, but missing customer response text fields.")
                return False
            if t_result["internal_note"] is not None:
                print(f" [FAILURE]: Triage route 'auto_triage' contains conflicting information: internal escalated notes are not empty strings for {tid}.")
                return False
        elif t_route == "human_review":
            if not t_result["internal_note"] or len(t_result["internal_note"].strip()) == 0:
                print(f" [FAILURE]: Escalated path 'human_review' triggered for {tid} is missing internal escalated operational justification logs.")
                return False
            if t_result["customer_reply"] is not None:
                print(f" [FAILURE]: Escalated path 'human_review' for {tid} contains a customer reply, which is forbidden.")
                return False

    print(" [PASSED]: System validation run completed successfully. All artifacts conform to functional requirements.")
    return True

if __name__ == "__main__":
    success = run_validation_suite()
    sys.exit(0 if success else 1)