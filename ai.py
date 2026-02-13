import heapq
import copy
from collections import deque

# ------------------- MAZE SETUP -------------------
maze = [
    ['S', '.', '.', '#', '.', '.'],
    ['#', '#', '.', '#', '.', '.'],
    ['.', '.', '.', '.', '.', 'G'],
    ['.', '#', '#', '#', '.', '.'],
    ['.', '.', '.', 'M', '.', '.']
]

ROWS = len(maze)
COLS = len(maze[0])

# ------------------- HELPER FUNCTIONS -------------------
def find_position(symbol):
    for i in range(ROWS):
        for j in range(COLS):
            if maze[i][j] == symbol:
                return (i, j)
    return None

def is_valid(x, y):
    return 0 <= x < ROWS and 0 <= y < COLS and maze[x][y] != '#'

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def print_maze(path=[]):
    temp = copy.deepcopy(maze)
    for (x, y) in path:
        if temp[x][y] not in ['S', 'G', 'M']:
            temp[x][y] = '*'

    for row in temp:
        print(" ".join(row))
    print()

# ------------------- UNINFORMED SEARCH (BFS) -------------------
def bfs(start, goal):
    queue = deque()
    queue.append((start, [start]))
    visited = set()
    visited.add(start)

    while queue:
        current, path = queue.popleft()

        if current == goal:
            return path

        x, y = current
        for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny) and (nx, ny) not in visited:
                visited.add((nx, ny))
                queue.append(((nx, ny), path + [(nx, ny)]))
    return None

# ------------------- UNINFORMED SEARCH (DFS) -------------------
def dfs(start, goal):
    stack = [(start, [start])]
    visited = set()
    visited.add(start)

    while stack:
        current, path = stack.pop()

        if current == goal:
            return path

        x, y = current
        for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny) and (nx, ny) not in visited:
                visited.add((nx, ny))
                stack.append(((nx, ny), path + [(nx, ny)]))
    return None

# ------------------- INFORMED SEARCH (GREEDY BEST FIRST) -------------------
def greedy_best_first(start, goal):
    pq = []
    heapq.heappush(pq, (manhattan(start, goal), start, [start]))
    visited = set()

    while pq:
        _, current, path = heapq.heappop(pq)

        if current == goal:
            return path

        if current in visited:
            continue
        visited.add(current)

        x, y = current
        for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny) and (nx, ny) not in visited:
                heapq.heappush(pq, (manhattan((nx, ny), goal), (nx, ny), path + [(nx, ny)]))
    return None

# ------------------- INFORMED SEARCH (A*) -------------------
def a_star(start, goal):
    pq = []
    heapq.heappush(pq, (0 + manhattan(start, goal), 0, start, [start]))
    visited = {}

    while pq:
        f, g, current, path = heapq.heappop(pq)

        if current == goal:
            return path

        if current in visited and visited[current] <= g:
            continue
        visited[current] = g

        x, y = current
        for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny):
                new_g = g + 1
                new_f = new_g + manhattan((nx, ny), goal)
                heapq.heappush(pq, (new_f, new_g, (nx, ny), path + [(nx, ny)]))
    return None

# ------------------- ADVERSARIAL SEARCH (MINIMAX + ALPHA BETA) -------------------
def evaluate(player, monster, goal):
    if player == monster:
        return -1000  # player loses
    if player == goal:
        return 1000   # player wins

    return -manhattan(player, goal) + manhattan(player, monster)

def get_moves(pos):
    x, y = pos
    moves = []
    for dx, dy in [(0,1), (0,-1), (1,0), (-1,0)]:
        nx, ny = x + dx, y + dy
        if is_valid(nx, ny):
            moves.append((nx, ny))
    return moves

def minimax(player, monster, goal, depth, is_max):
    if depth == 0 or player == monster or player == goal:
        return evaluate(player, monster, goal), None

    if is_max:
        best_val = -float('inf')
        best_move = None
        for move in get_moves(player):
            val, _ = minimax(move, monster, goal, depth-1, False)
            if val > best_val:
                best_val = val
                best_move = move
        return best_val, best_move

    else:
        best_val = float('inf')
        best_move = None
        for move in get_moves(monster):
            val, _ = minimax(player, move, goal, depth-1, True)
            if val < best_val:
                best_val = val
                best_move = move
        return best_val, best_move

def alpha_beta(player, monster, goal, depth, alpha, beta, is_max):
    if depth == 0 or player == monster or player == goal:
        return evaluate(player, monster, goal), None

    if is_max:
        best_val = -float('inf')
        best_move = None
        for move in get_moves(player):
            val, _ = alpha_beta(move, monster, goal, depth-1, alpha, beta, False)
            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, best_val)
            if beta <= alpha:
                break
        return best_val, best_move

    else:
        best_val = float('inf')
        best_move = None
        for move in get_moves(monster):
            val, _ = alpha_beta(player, move, goal, depth-1, alpha, beta, True)
            if val < best_val:
                best_val = val
                best_move = move
            beta = min(beta, best_val)
            if beta <= alpha:
                break
        return best_val, best_move

# ------------------- GAME SIMULATION -------------------
def play_game(use_alpha_beta=False):
    player = find_position('S')
    monster = find_position('M')
    goal = find_position('G')

    print("\n🎮 GAME STARTED: Player vs Monster")
    print("Player = S, Monster = M, Goal = G\n")

    for turn in range(20):
        print(f"--- TURN {turn+1} ---")

        # Player move
        if use_alpha_beta:
            _, move = alpha_beta(player, monster, goal, 4, -float('inf'), float('inf'), True)
        else:
            _, move = minimax(player, monster, goal, 4, True)

        if move:
            player = move

        if player == goal:
            print("🎉 Player reached the GOAL! YOU WIN!")
            return

        if player == monster:
            print("💀 Monster caught the Player! YOU LOSE!")
            return

        # Monster move
        if use_alpha_beta:
            _, move = alpha_beta(player, monster, goal, 4, -float('inf'), float('inf'), False)
        else:
            _, move = minimax(player, monster, goal, 4, False)

        if move:
            monster = move

        if player == monster:
            print("💀 Monster caught the Player! YOU LOSE!")
            return

        # Display board
        temp = copy.deepcopy(maze)
        for i in range(ROWS):
            for j in range(COLS):
                if temp[i][j] not in ['#', 'G']:
                    temp[i][j] = '.'

        temp[player[0]][player[1]] = 'S'
        temp[monster[0]][monster[1]] = 'M'
        temp[goal[0]][goal[1]] = 'G'

        for row in temp:
            print(" ".join(row))
        print()

    print("⏳ Game ended (turn limit reached).")

# ------------------- MAIN MENU -------------------
def main():
    start = find_position('S')
    goal = find_position('G')

    while True:
        print("\n========== AI MAZE PROJECT ==========")
        print("1. BFS (Uninformed Search)")
        print("2. DFS (Uninformed Search)")
        print("3. Greedy Best First (Informed Search)")
        print("4. A* Search (Informed Search)")
        print("5. Play Game using Minimax (Adversarial Search)")
        print("6. Play Game using Alpha-Beta (Adversarial Search)")
        print("7. Exit")

        choice = input("Enter your choice: ")

        if choice == '1':
            path = bfs(start, goal)
            print("\n✅ BFS Path Found:\n")
            print_maze(path)

        elif choice == '2':
            path = dfs(start, goal)
            print("\n✅ DFS Path Found:\n")
            print_maze(path)

        elif choice == '3':
            path = greedy_best_first(start, goal)
            print("\n✅ Greedy Best First Path Found:\n")
            print_maze(path)

        elif choice == '4':
            path = a_star(start, goal)
            print("\n✅ A* Path Found:\n")
            print_maze(path)

        elif choice == '5':
            play_game(use_alpha_beta=False)

        elif choice == '6':
            play_game(use_alpha_beta=True)

        elif choice == '7':
            print("Exiting... Bye 👋")
            break

        else:
            print("❌ Invalid choice. Try again!")

# ------------------- RUN PROGRAM -------------------
if __name__ == "__main__":
    main()
