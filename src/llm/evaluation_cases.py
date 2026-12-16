"""Ten plain-language dispatcher test requests (Task 4, step 2).

Written as a dispatcher would speak, like the brief's examples ("deliver
stop 3 first", "is the east corridor risky now"). ``expected_arguments``
lists the values a correct call must contain; ``expect_rejected`` marks a
request that validation must stop.
"""

EVALUATION_CASES = [
    {"id": 1, "prompt": "Deliver stop 3 first.",
     "expected_tool": "plan_route", "expected_arguments": {"first_stop": 3}},
    {"id": 2, "prompt": "Is the east corridor risky now?",
     "expected_tool": "query_risk", "expected_arguments": {"area": "east"}},
    {"id": 3, "prompt": "What is the probability of a delay on a rainy rush-hour day?",
     "expected_tool": "query_risk",
     "expected_arguments": {"evidence": {"weather": True, "rush_hour": True}}},
    {"id": 4, "prompt": "Vehicle 0 broke down at slot 9. Fix the rest of today's schedule.",
     "expected_tool": "reschedule",
     "expected_arguments": {"event": "vehicle_breakdown", "slot": 9, "vehicle": 0}},
    {"id": 5, "prompt": "The depot has a power cut in slot 5, replan the parcels from there.",
     "expected_tool": "reschedule", "expected_arguments": {"event": "depot_outage", "slot": 5}},
    {"id": 6, "prompt": "Run today's deliveries and tell me how many parcels were on time.",
     "expected_tool": "simulate", "expected_arguments": {}},
    {"id": 7, "prompt": "How does the planner-only setup C0 do over 3 days?",
     "expected_tool": "simulate", "expected_arguments": {"configuration": "C0", "days": 3}},
    {"id": 8, "prompt": "There is a concert in the north today. Plan a safe route to stops 2 and 3.",
     "expected_tool": "plan_route",
     "expected_arguments": {"stops": [2, 3], "event_area": "north"}},
    {"id": 9, "prompt": "How likely is a sensor outage given a delay and congestion?",
     "expected_tool": "query_risk",
     "expected_arguments": {"variable": "sensor_outage",
                            "evidence": {"delivery_delay": True, "congestion": True}}},
    {"id": 10, "prompt": "Deliver stop 9 first.",
     "expected_tool": "plan_route", "expected_arguments": {}, "expect_rejected": True},
]
