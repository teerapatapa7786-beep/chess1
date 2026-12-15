#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <cstring>
#include <random>
#include <chrono>
#include <thread>
#include <mutex>
#include <atomic>
#include <curl/curl.h>

using namespace std;

const string SUPABASE_URL = getenv("SUPABASE_URL") ? getenv("SUPABASE_URL") : "";
const string SUPABASE_KEY = getenv("SUPABASE_SERVICE_KEY") ? getenv("SUPABASE_SERVICE_KEY") : "";

const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 128;
const int NUM_ARENAS = 250; // 250 กระดานคู่ขนาน
const string MODEL_FILE = "chess_ai_weights.bin";

struct TrainingSample {
    long long slotId;
    string fen;
    double score;
};

struct Move { int fromR, fromC, toR, toC; };

mutex championMutex;
mutex dbMutex;
mutex liveStateMutex;

atomic<long long> nextGameTicket(0);
atomic<long long> nextMilestone(2);
atomic<int> globalGeneration(1);
atomic<bool> isRunning(true);

TrainingSample latestArenaFrames[NUM_ARENAS + 1];
bool arenaFrameReady[NUM_ARENAS + 1] = {false};

size_t WriteCallback(void* contents, size_t size, size_t nmemb, string* userp) {
    userp->append((char*)contents, size * nmemb);
    return size * nmemb;
}

void bulkUpsertToSupabase(const vector<TrainingSample>& batch) {
    if (batch.empty() || SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return;
    lock_guard<mutex> lock(dbMutex);

    CURL* curl = curl_easy_init();
    if (!curl) return;

    string url = SUPABASE_URL + "/rest/v1/chess_training_buffer";
    stringstream json;
    json << "[";
    for (size_t i = 0; i < batch.size(); ++i) {
        json << "{\"slot_id\":" << batch[i].slotId
             << ",\"fen\":\"" << batch[i].fen
             << "\",\"score\":" << batch[i].score << "}";
        if (i < batch.size() - 1) json << ",";
    }
    json << "]";
    string jsonStr = json.str();

    string response;
    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, ("Authorization: Bearer " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Prefer: resolution=merge-duplicates");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, jsonStr.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);

    curl_easy_perform(curl);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

void uploadWeightsToSupabase(const string& localFilePath) {
    if (SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return;
    ifstream file(localFilePath, ios::binary);
    if (!file) return;
    string fileContent((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
    file.close();

    CURL* curl = curl_easy_init();
    if (!curl) return;

    string url = SUPABASE_URL + "/storage/v1/object/ai-models/chess_ai_weights.bin";
    string response;
    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, ("Authorization: Bearer " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, "Content-Type: application/octet-stream");
    headers = curl_slist_append(headers, "x-upsert: true");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, "POST");
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, fileContent.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, fileContent.size());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);

    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    if (res == CURLE_OK && (httpCode == 200 || httpCode == 201)) {
        cout << "[Evolution] Gen #" << globalGeneration.load() << " Champion Weights Saved! (Total Games: " << nextGameTicket.load() << ")" << endl;
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

bool downloadWeightsFromSupabase(const string& localFilePath) {
    if (SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return false;
    CURL* curl = curl_easy_init();
    if (!curl) return false;

    string url = SUPABASE_URL + "/storage/v1/object/ai-models/chess_ai_weights.bin";
    string responseData;
    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, ("Authorization: Bearer " + SUPABASE_KEY).c_str());

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &responseData);

    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res == CURLE_OK && httpCode == 200) {
        ofstream out(localFilePath, ios::binary);
        out.write(responseData.data(), responseData.size());
        out.close();
        cout << "[Storage] Loaded Latest Champion Brain!" << endl;
        return true;
    }
    return false;
}

class ChessBoard {
public:
    char board[8][8];
    bool whiteTurn;
    int halfMoveClock;

    ChessBoard() { reset(); }

    void reset() {
        const char* init[8] = {
            "rnbqkbnr", "pppppppp", "........", "........",
            "........", "........", "PPPPPPPP", "RNBQKBNR"
        };
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) board[r][c] = init[r][c];
        whiteTurn = true;
        halfMoveClock = 0;
    }

    string toFENWithMeta(int arenaId, int gen, long long matchNum, const string& resultTag = "") const {
        stringstream ss;
        for (int r = 0; r < 8; ++r) {
            int empty = 0;
            for (int c = 0; c < 8; ++c) {
                if (board[r][c] == '.') empty++;
                else {
                    if (empty > 0) { ss << empty; empty = 0; }
                    ss << board[r][c];
                }
            }
            if (empty > 0) ss << empty;
            if (r < 7) ss << "/";
        }
        ss << (whiteTurn ? " w " : " b ") << "- - 0 1 |A:" << arenaId << "|G:" << gen << "|M:" << matchNum;
        if (!resultTag.empty()) ss << "|R:" << resultTag;
        return ss.str();
    }

    inline bool isWhitePiece(char p) const { return p >= 'A' && p <= 'Z'; }
    inline bool isBlackPiece(char p) const { return p >= 'a' && p <= 'z'; }
    inline bool inBounds(int r, int c) const { return (r & ~7) == 0 && (c & ~7) == 0; }

    double getMaterialScore() const {
        double score = 0;
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) {
                switch (board[r][c]) {
                    case 'P': score += 1.0; break; case 'p': score -= 1.0; break;
                    case 'N': score += 3.0; break; case 'n': score -= 3.0; break;
                    case 'B': score += 3.2; break; case 'b': score -= 3.2; break;
                    case 'R': score += 5.0; break; case 'r': score -= 5.0; break;
                    case 'Q': score += 9.0; break; case 'q': score -= 9.0; break;
                    case 'K': score += 100.0; break; case 'k': score -= 100.0; break;
                }
            }
        return score;
    }

    int generateMoves(Move* moves) const {
        int count = 0;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                char p = board[r][c];
                if (p == '.' || (whiteTurn && !isWhitePiece(p)) || (!whiteTurn && !isBlackPiece(p))) continue;
                char type = (p >= 'A' && p <= 'Z') ? (p + 32) : p;
                int dir = isWhitePiece(p) ? -1 : 1;

                if (type == 'p') {
                    if (inBounds(r + dir, c) && board[r + dir][c] == '.') {
                        moves[count++] = {r, c, r + dir, c};
                        if (r == (isWhitePiece(p) ? 6 : 1) && board[r + 2 * dir][c] == '.')
                            moves[count++] = {r, c, r + 2 * dir, c};
                    }
                    int dcs[2] = {-1, 1};
                    for (int dc : dcs) {
                        int nr = r + dir, nc = c + dc;
                        if (inBounds(nr, nc) && board[nr][nc] != '.' && isWhitePiece(p) != isWhitePiece(board[nr][nc]))
                            moves[count++] = {r, c, nr, nc};
                    }
                } else if (type == 'n') {
                    const int drs[8] = {-2,-2,-1,-1,1,1,2,2}, dcs[8] = {-1,1,-2,2,-2,2,-1,1};
                    for (int i = 0; i < 8; ++i) {
                        int nr = r + drs[i], nc = c + dcs[i];
                        if (inBounds(nr, nc) && (board[nr][nc] == '.' || isWhitePiece(p) != isWhitePiece(board[nr][nc])))
                            moves[count++] = {r, c, nr, nc};
                    }
                } else if (type == 'k') {
                    for (int dr = -1; dr <= 1; ++dr)
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            int nr = r + dr, nc = c + dc;
                            if (inBounds(nr, nc) && (board[nr][nc] == '.' || isWhitePiece(p) != isWhitePiece(board[nr][nc])))
                                moves[count++] = {r, c, nr, nc};
                        }
                } else {
                    const int dirs[8][2] = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
                    int startIdx = (type == 'b') ? 4 : 0;
                    int endIdx = (type == 'r') ? 4 : 8;
                    for (int d = startIdx; d < endIdx; ++d) {
                        int nr = r + dirs[d][0], nc = c + dirs[d][1];
                        while (inBounds(nr, nc)) {
                            if (board[nr][nc] == '.') moves[count++] = {r, c, nr, nc};
                            else {
                                if (isWhitePiece(p) != isWhitePiece(board[nr][nc])) moves[count++] = {r, c, nr, nc};
                                break;
                            }
                            nr += dirs[d][0]; nc += dirs[d][1];
                        }
                    }
                }
            }
        }
        return count;
    }

    void makeMove(const Move& m) {
        char p = board[m.fromR][m.fromC];
        if (board[m.toR][m.toC] != '.' || p == 'P' || p == 'p') halfMoveClock = 0;
        else halfMoveClock++;

        board[m.toR][m.toC] = p;
        board[m.fromR][m.fromC] = '.';
        if (p == 'P' && m.toR == 0) board[m.toR][m.toC] = 'Q';
        if (p == 'p' && m.toR == 7) board[m.toR][m.toC] = 'q';
        whiteTurn = !whiteTurn;
    }

    int checkGameOver() const {
        bool hasWhiteKing = false, hasBlackKing = false;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                if (board[r][c] == 'K') hasWhiteKing = true;
                if (board[r][c] == 'k') hasBlackKing = true;
            }
        }
        if (!hasBlackKing) return 1;
        if (!hasWhiteKing) return -1;
        if (halfMoveClock >= 50) return 2;
        return 0;
    }
};

inline double fastTanh(double x) {
    if (x < -3.0) return -1.0;
    if (x > 3.0) return 1.0;
    double x2 = x * x;
    return x * (27.0 + x2) / (27.0 + 9.0 * x2);
}

class ChessAI {
public:
    double weightsInputHidden[INPUT_SIZE][HIDDEN_SIZE];
    double weightsHiddenOutput[HIDDEN_SIZE];
    double hiddenBias[HIDDEN_SIZE];
    double outputBias;

    ChessAI() {
        memset(weightsInputHidden, 0, sizeof(weightsInputHidden));
        memset(weightsHiddenOutput, 0, sizeof(weightsHiddenOutput));
        memset(hiddenBias, 0, sizeof(hiddenBias));
        outputBias = 0.0;
    }

    void initRandom() {
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<> dis(-0.1, 0.1);
        for (int i = 0; i < INPUT_SIZE; ++i)
            for (int j = 0; j < HIDDEN_SIZE; ++j)
                weightsInputHidden[i][j] = dis(gen);
        for (int j = 0; j < HIDDEN_SIZE; ++j)
            weightsHiddenOutput[j] = dis(gen);
    }

    ChessAI createMutatedChild(mt19937& gen, double mutationRate = 0.06, double mutationStrength = 0.1) const {
        ChessAI child = *this;
        uniform_real_distribution<> prob(0.0, 1.0);
        normal_distribution<> noise(0.0, mutationStrength);

        for (int i = 0; i < INPUT_SIZE; ++i)
            for (int j = 0; j < HIDDEN_SIZE; ++j)
                if (prob(gen) < mutationRate) child.weightsInputHidden[i][j] += noise(gen);
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            if (prob(gen) < mutationRate) child.weightsHiddenOutput[j] += noise(gen);
            if (prob(gen) < mutationRate) child.hiddenBias[j] += noise(gen);
        }
        if (prob(gen) < mutationRate) child.outputBias += noise(gen);
        return child;
    }

    // บันทึกสมอง + ฝังเลข Generation และจำนวนเกมไว้ท้ายไฟล์ (16 Bytes)
    void saveModel(const string& filename, int currentGen, long long totalGames) const {
        ofstream out(filename, ios::binary);
        if (!out) return;
        out.write(reinterpret_cast<const char*>(weightsInputHidden), sizeof(weightsInputHidden));
        out.write(reinterpret_cast<const char*>(weightsHiddenOutput), sizeof(weightsHiddenOutput));
        out.write(reinterpret_cast<const char*>(hiddenBias), sizeof(hiddenBias));
        out.write(reinterpret_cast<const char*>(&outputBias), sizeof(outputBias));
        out.write(reinterpret_cast<const char*>(&currentGen), sizeof(currentGen));
        int pad = 0;
        out.write(reinterpret_cast<const char*>(&pad), sizeof(pad)); // จัดเรียง 8-byte alignment
        out.write(reinterpret_cast<const char*>(&totalGames), sizeof(totalGames));
        out.close();
    }

    // โหลดสมอง + อ่านเลข Generation และจำนวนเกมที่ฝังไว้ท้ายไฟล์
    bool loadModel(const string& filename, int& outGen, long long& outGames) {
        ifstream in(filename, ios::binary);
        if (!in) return false;
        in.read(reinterpret_cast<char*>(weightsInputHidden), sizeof(weightsInputHidden));
        in.read(reinterpret_cast<char*>(weightsHiddenOutput), sizeof(weightsHiddenOutput));
        in.read(reinterpret_cast<char*>(hiddenBias), sizeof(hiddenBias));
        in.read(reinterpret_cast<char*>(&outputBias), sizeof(outputBias));

        if (in.peek() != EOF) {
            int pad = 0;
            in.read(reinterpret_cast<char*>(&outGen), sizeof(outGen));
            in.read(reinterpret_cast<char*>(&pad), sizeof(pad));
            in.read(reinterpret_cast<char*>(&outGames), sizeof(outGames));
        }
        in.close();
        return true;
    }

    double evaluateBoard(const ChessBoard& cb) const {
        int activeFeatures[32];
        int featCount = 0;

        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                int pieceIdx = -1;
                switch (cb.board[r][c]) {
                    case 'P': pieceIdx = 0; break; case 'N': pieceIdx = 1; break;
                    case 'B': pieceIdx = 2; break; case 'R': pieceIdx = 3; break;
                    case 'Q': pieceIdx = 4; break; case 'K': pieceIdx = 5; break;
                    case 'p': pieceIdx = 6; break; case 'n': pieceIdx = 7; break;
                    case 'b': pieceIdx = 8; break; case 'r': pieceIdx = 9; break;
                    case 'q': pieceIdx = 10; break; case 'k': pieceIdx = 11; break;
                }
                if (pieceIdx != -1) activeFeatures[featCount++] = (pieceIdx * 64) + (r * 8 + c);
            }
        }

        double outputSum = outputBias;
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            double sum = hiddenBias[j];
            for (int k = 0; k < featCount; ++k) {
                sum += weightsInputHidden[activeFeatures[k]][j];
            }
            outputSum += fastTanh(sum) * weightsHiddenOutput[j];
        }
        return outputSum + (cb.getMaterialScore() * 0.15);
    }

    Move chooseBestMove(const ChessBoard& cb, mt19937& gen, double explorationNoise = 0.0) const {
        Move moves[256];
        int moveCount = cb.generateMoves(moves);
        if (moveCount == 0) return {-1, -1, -1, -1};

        Move bestMove = moves[0];
        double bestScore = cb.whiteTurn ? -1e9 : 1e9;
        normal_distribution<> noise(0.0, explorationNoise);

        for (int i = 0; i < moveCount; ++i) {
            ChessBoard nextBoard = cb;
            nextBoard.makeMove(moves[i]);
            double score = evaluateBoard(nextBoard);
            if (explorationNoise > 0.0) score += noise(gen);
            if ((cb.whiteTurn && score > bestScore) || (!cb.whiteTurn && score < bestScore)) {
                bestScore = score; bestMove = moves[i];
            }
        }
        return bestMove;
    }
};

void liveBroadcasterWorker() {
    while (isRunning.load()) {
        this_thread::sleep_for(chrono::milliseconds(800));
        vector<TrainingSample> snapshotBatch;
        snapshotBatch.reserve(NUM_ARENAS);
        {
            lock_guard<mutex> lock(liveStateMutex);
            int latestGen = globalGeneration.load();
            for (int i = 1; i <= NUM_ARENAS; ++i) {
                if (arenaFrameReady[i]) {
                    string fen = latestArenaFrames[i].fen;
                    size_t gPos = fen.find("|G:");
                    size_t mPos = fen.find("|M:");
                    if (gPos != string::npos && mPos != string::npos) {
                        fen = fen.substr(0, gPos) + "|G:" + to_string(latestGen) + fen.substr(mPos);
                    }
                    snapshotBatch.push_back({i, fen, latestArenaFrames[i].score});
                }
            }
        }
        if (!snapshotBatch.empty()) {
            bulkUpsertToSupabase(snapshotBatch);
        }
    }
}

void updateArenaLiveBuffer(int arenaId, const ChessBoard& board, long long matchNum, double evalScore) {
    lock_guard<mutex> lock(liveStateMutex);
    int latestGen = globalGeneration.load();
    latestArenaFrames[arenaId] = {arenaId, board.toFENWithMeta(arenaId, latestGen, matchNum), evalScore};
    arenaFrameReady[arenaId] = true;
}

void arenaWorker(int arenaId, ChessAI* sharedChampion) {
    this_thread::sleep_for(chrono::milliseconds((arenaId % 50) * 10));
    mt19937 gen(random_device{}() + arenaId * 1337);
    
    // สนาม 1-25 เดินจังหวะแอนิเมชัน (500ms) ส่วนสนาม 26-250 รันเทอร์โบ (10ms)
    int stepDelayMs = (arenaId <= 25) ? 500 : 10;

    while (isRunning.load()) {
        ChessAI currentChamp;
        {
            lock_guard<mutex> lock(championMutex);
            currentChamp = *sharedChampion;
        }

        ChessAI challenger = currentChamp.createMutatedChild(gen, 0.06, 0.1);
        int challengerPoints = 0;

        for (int side = 0; side < 2; ++side) {
            long long matchNum = ++nextGameTicket;
            ChessBoard board;
            int turnCount = 0;
            const int MAX_TURNS = 140;

            updateArenaLiveBuffer(arenaId, board, matchNum, 0.0);

            int gameResult = 0;
            while (turnCount < MAX_TURNS) {
                int status = board.checkGameOver();
                if (status != 0) {
                    if (status == 1) gameResult = 1;
                    else if (status == -1) gameResult = -1;
                    else {
                        double mat = board.getMaterialScore();
                        gameResult = (mat > 1.5) ? 1 : ((mat < -1.5) ? -1 : 0);
                    }
                    break;
                }

                bool whiteIsChallenger = (side == 0);
                const ChessAI& activeAI = (board.whiteTurn == whiteIsChallenger) ? challenger : currentChamp;

                Move chosen = activeAI.chooseBestMove(board, gen, 0.02);
                if (chosen.fromR == -1) {
                    double mat = board.getMaterialScore();
                    gameResult = (mat > 1.5) ? 1 : ((mat < -1.5) ? -1 : 0);
                    break;
                }

                board.makeMove(chosen);
                turnCount++;

                updateArenaLiveBuffer(arenaId, board, matchNum, currentChamp.evaluateBoard(board));
                this_thread::sleep_for(chrono::milliseconds(stepDelayMs));
            }

            if (turnCount >= MAX_TURNS && gameResult == 0) {
                double mat = board.getMaterialScore();
                gameResult = (mat > 1.5) ? 1 : ((mat < -1.5) ? -1 : 0);
            }

            if (side == 0) challengerPoints += gameResult;
            else challengerPoints -= gameResult;

            long long targetMilestone = nextMilestone.load();
            if (matchNum == targetMilestone) {
                long long nextVal = (targetMilestone <= 3000000000LL) ? (targetMilestone * targetMilestone) : targetMilestone;
                if (nextMilestone.compare_exchange_strong(targetMilestone, nextVal)) {
                    string resTag = (gameResult == 1) ? "White Win" : (gameResult == -1 ? "Black Win" : "Draw");
                    int latestGen = globalGeneration.load();
                    bulkUpsertToSupabase({{100000 + matchNum, board.toFENWithMeta(arenaId, latestGen, matchNum, resTag), board.getMaterialScore()}});
                    cout << "[Milestone] Saved Final Board of Game #" << matchNum << " (Gen #" << latestGen << ")" << endl;
                }
            }
        }

        if (challengerPoints > 0) {
            lock_guard<mutex> lock(championMutex);
            *sharedChampion = challenger;
            int newGen = ++globalGeneration;
            long long totalGames = nextGameTicket.load();
            cout << "[VICTORY - Arena #" << arenaId << "] Promoted to Gen #" << newGen << " (Total Games: " << totalGames << ")" << endl;
            sharedChampion->saveModel(MODEL_FILE, newGen, totalGames);
            uploadWeightsToSupabase(MODEL_FILE);
        }
    }
}

int main() {
    curl_global_init(CURL_GLOBAL_ALL);

    ChessAI champion;
    int loadedGen = 1;
    long long loadedGames = 0;

    if (!downloadWeightsFromSupabase(MODEL_FILE) || !champion.loadModel(MODEL_FILE, loadedGen, loadedGames)) {
        champion.initRandom();
        champion.saveModel(MODEL_FILE, 1, 0);
        uploadWeightsToSupabase(MODEL_FILE);
    } else {
        globalGeneration.store(loadedGen);
        nextGameTicket.store(loadedGames);
        long long ms = 2;
        while (ms <= loadedGames && ms <= 3000000000LL) ms *= ms;
        nextMilestone.store(ms);
        cout << "[Resume] Resumed at Gen #" << loadedGen << " | Total Games: " << loadedGames << endl;
    }

    cout << "[System] Launching 250 Parallel Arenas (25 Live Animated + 225 Turbo)..." << endl;

    thread broadcaster(liveBroadcasterWorker);

    vector<thread> arenas;
    for (int i = 1; i <= NUM_ARENAS; ++i) {
        arenas.emplace_back(arenaWorker, i, &champion);
    }

    for (auto& t : arenas) {
        t.join();
    }
    isRunning = false;
    broadcaster.join();

    curl_global_cleanup();
    return 0;
}
