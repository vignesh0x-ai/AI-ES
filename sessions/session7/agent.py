import heapq
# S start, G goal, # wall, c crowded corridor cell
MAP = ["S..cccc..G",
       ".##.##.##.",
       ".##.##.##.",
       ".........."]
ROWS, COLS = len(MAP), len(MAP[0])
START, GOAL = (0, 0), (0, 9)

def h(a):                       # Manhattan distance (admissible)
    return abs(a[0]-GOAL[0]) + abs(a[1]-GOAL[1])

def neighbours(p, blocked):
    for dr, dc in ((-1,0),(0,1),(1,0),(0,-1)):
        r, c = p[0]+dr, p[1]+dc
        if 0 <= r < ROWS and 0 <= c < COLS and MAP[r][c] != '#' and (r, c) not in blocked:
            yield (r, c)

def step_cost(cell, w_risk):    # time + weighted risk
    crowded = MAP[cell[0]][cell[1]] == 'c'
    return (2 if crowded else 1) + (w_risk if crowded else 0)

def astar(start, blocked, w_risk):
    queue, seen = [(h(start), 0, start, [])], set()
    while queue:
        _, g, node, path = heapq.heappop(queue)
        if node == GOAL:
            return path
        if node in seen:
            continue
        seen.add(node)
        for n in neighbours(node, blocked):
            ng = g + step_cost(n, w_risk)
            heapq.heappush(queue, (ng + h(n), ng, n, path + [n]))
    return None

def run(agent, obstacle=None, w_risk=3, deadline=18, sense=1):
    pos, known, time, risk, moves, replans = START, set(), 0, 0, 0, 0
    while pos != GOAL and moves < 40:
        if obstacle and abs(pos[0]-obstacle[0]) + abs(pos[1]-obstacle[1]) <= sense:
            if obstacle not in known:
                known.add(obstacle); replans += 1             # update state
        if agent == "reflex":      # no memory: step that looks closest to goal
            nxt = min(neighbours(pos, known), key=h)
        else:                      # utility-based: plan, act one step, re-check
            path = astar(pos, known, w_risk)
            if agent == "adaptive" and path:   # late? accept more (slow) risk
                eta = sum(2 if MAP[r][c] == 'c' else 1 for r, c in path)
                if time + eta > deadline:
                    path = astar(pos, known, 0)
            if not path: break     # safe stop and call staff
            nxt = path[0]
        crowded = MAP[nxt[0]][nxt[1]] == 'c'
        time += 2 if crowded else 1
        risk += 1 if crowded else 0
        moves += 1; pos = nxt
    return (pos == GOAL, time, moves, risk, replans, time <= deadline and pos == GOAL)

CASES = [("Normal",   None,   3, 18),
         ("Obstacle", (3, 6), 3, 20),
         ("Urgent",   None, 0.2, 14),
         ("Top block", (0, 5), 3, 20)]
if __name__ == "__main__":
    print("case, agent, reached, time, moves, risk, replans, on_time")
    for name, obs, w, dl in CASES:
        for a in ("reflex", "utility", "adaptive"):
            print(name, a, *run(a, obs, w, dl), sep=", ")
    for rng in (1, 2, 3, 4):
        print("sense", rng, *run("utility", (3, 6), 3, 20, rng), sep=", ")
