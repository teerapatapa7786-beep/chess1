#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <random>
#include <chrono>
#include <thread>
#include <algorithm>
#include <curl/curl.h>

using namespace std;

const string SUPABASE_URL = getenv("SUPABASE_URL") ? getenv("SUPABASE_URL") : "";
const string SUPABASE_KEY = getenv("SUPABASE_SERVICE_KEY") ? getenv("SUPABASE_SERVICE_KEY") : "";

const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 128;
const string MODEL_FILE = "chess_ai_weights.bin";

struct TrainingSample {
    long long slotId;
    string fen;
    double score;
};

struct Move {
    int fromR, fromC, toR, toC;
};

// ==========================================
// 1. ระบบเชื่อมต่อ Supabase (DB & Storage)
// ==========================================
size_t WriteCallback(void* contents, size_t size, size_t nmemb, string* userp) {
    userp->append((char*)contents, size * nmemb);
    return size * nmemb;
}

void bulkUpsertToSupabase(const vector<TrainingSample>& batch) {
    if (batch.empty() || SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return;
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
        cout << "[Evolution] New Champion Weights Saved to Cloud!" << endl;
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

// ==========================================
// 2. กติกาและกระดานหมากรุกสากล (Chess Engine)
// ==========================================
class ChessBoard {
public:
    char board[8][8];
    bool whiteTurn;
    int halfMoveClock;

    ChessBoard() { reset(); }

    void reset() {
        const char* init[8] = {
            "rnbqkbnr",
            "pppppppp",
            "........",
            "........",
            "........",
            "........",
            "PPPPPPPP",
            "RNBQKBNR"
        };
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c)
                board[r][c] = init[r][c];
        whiteTurn = true;
        halfMoveClock = 0;
    }

    string toFEN() const {
        stringstream ss;
        for (int r = 0; r < 8; ++r) {
            int empty = 0;
            for (int c = 0; c < 8; ++c) {
                if (board[r][c] == '.') {
                    empty++;
                } else {
                    if (empty > 0) { ss << empty; empty = 0; }
                    ss << board[r][c];
                }
            }
            if (empty > 0) ss << empty;
            if (r < 7) ss << "/";
        }
        ss << (whiteTurn ? " w " : " b ") << "- - 0 1";
        return ss.str();
    }

    bool isWhitePiece(char p) const { return p >= 'A' && p <= 'Z'; }
    bool isBlackPiece(char p) const { return p >= 'a' && p <= 'z'; }
    bool inBounds(int r, int c) const { return r >= 0 && r < 8 && c >= 0 && c < 8; }

    // ประเมินคะแนนตามตัวหมากจริงบนกระดาน (ใช้ตัดสินผลแพ้ชนะตอนจบเกม)
    double getMaterialScore() const {
        double score = 0;
        for (int r = 0; r < 8; ++r) {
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
        }
        return score;
    }

    vector<Move> generateMoves() const {
        vector<Move> moves;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                char p = board[r][c];
                if (p == '.') continue;
                if (whiteTurn && !isWhitePiece(p)) continue;
                if (!whiteTurn && !isBlackPiece(p)) continue;

                char type = tolower(p);
                int dir = isWhitePiece(p) ? -1 : 1;

                if (type == 'p') {
                    // เดินหน้า 1 ช่อง
                    if (inBounds(r + dir, c) && board[r + dir][c] == '.') {
                        moves.push_back({r, c, r + dir, c});
                        // เดินหน้า 2 ช่องจากจุดเริ่มต้น
                        int startRow = isWhitePiece(p) ? 6 : 1;
                        if (r == startRow && board[r + 2 * dir][c] == '.') {
                            moves.push_back({r, c, r + 2 * dir, c});
                        }
                    }
                    // กินเฉียง
                    for (int dc : {-1, 1}) {
                        int nr = r + dir, nc = c + dc;
                        if (inBounds(nr, nc) && board[nr][nc] != '.') {
                            if (isWhitePiece(p) != isWhitePiece(board[nr][nc])) {
                                moves.push_back({r, c, nr, nc});
                            }
                        }
                    }
                } else if (type == 'n') {
                    int drs[] = {-2, -2, -1, -1, 1, 1, 2, 2};
                    int dcs[] = {-1, 1, -2, 2, -2, 2, -1, 1};
                    for (int i = 0; i < 8; ++i) {
                        int nr = r + drs[i], nc = c + dcs[i];
                        if (inBounds(nr, nc) && (board[nr][nc] == '.' || isWhitePiece(p) != isWhitePiece(board[nr][nc])))
                            moves.push_back({r, c, nr, nc});
                    }
                } else if (type == 'k') {
                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            int nr = r + dr, nc = c + dc;
                            if (inBounds(nr, nc) && (board[nr][nc] == '.' || isWhitePiece(p) != isWhitePiece(board[nr][nc])))
                                moves.push_back({r, c, nr, nc});
                        }
                    }
                } else {
                    // เรือ (r), บิชอป (b), ควีน (q)
                    vector<pair<int, int>> dirs;
                    if (type == 'r' || type == 'q') {
                        dirs.push_back({-1, 0}); dirs.push_back({1, 0});
                        dirs.push_back({0, -1}); dirs.push_back({0, 1});
                    }
                    if (type == 'b' || type == 'q') {
                        dirs.push_back({-1, -1}); dirs.push_back({-1, 1});
                        dirs.push_back({1, -1}); dirs.push_back({1, 1});
                    }
                    for (auto d : dirs) {
                        int nr = r + d.first, nc = c + d.second;
                        while (inBounds(nr, nc)) {
                            if (board[nr][nc] == '.') {
                                moves.push_back({r, c, nr, nc});
                            } else {
                                if (isWhitePiece(p) != isWhitePiece(board[nr][nc]))
                                    moves.push_back({r, c, nr, nc});
                                break;
                            }
                            nr += d.first; nc += d.second;
                        }
                    }
                }
            }
        }
        return moves;
    }

    void makeMove(const Move& m) {
        char p = board[m.fromR][m.fromC];
        if (board[m.toR][m.toC] != '.' || tolower(p) == 'p') halfMoveClock = 0;
        else halfMoveClock++;

        board[m.toR][m.toC] = p;
        board[m.fromR][m.fromC] = '.';

        // โปรโมทเบี้ยเป็นควีนเมื่อถึงสุดกระดาน
        if (p == 'P' && m.toR == 0) board[m.toR][m.toC] = 'Q';
        if (p == 'p' && m.toR == 7) board[m.toR][m.toC] = 'q';

        whiteTurn = !whiteTurn;
    }

    // เช็กสถานะจบเกม: 0 = ยังไม่จบ, 1 = ขาวชนะ, -1 = ดำชนะ, 2 = เสมอ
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
        if (halfMoveClock >= 50 || generateMoves().empty()) return 2;
        return 0;
    }
};

// ==========================================
// 3. สมอง AI (Neural Network & Evolution)
// ==========================================
class ChessAI {
public:
    vector<vector<double>> weightsInputHidden;
    vector<double> weightsHiddenOutput;
    vector<double> hiddenBias;
    double outputBias;

    ChessAI() {
        weightsInputHidden.resize(INPUT_SIZE, vector<double>(HIDDEN_SIZE, 0.0));
        weightsHiddenOutput.resize(HIDDEN_SIZE, 0.0);
        hiddenBias.resize(HIDDEN_SIZE, 0.0);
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

    // โคลนสมองและปรับแต่งพันธุกรรมเล็กน้อย (Mutation) เพื่อสร้างผู้ท้าชิง
    ChessAI createMutatedChild(mt19937& gen, double mutationRate = 0.05, double mutationStrength = 0.08) const {
        ChessAI child = *this;
        uniform_real_distribution<> prob(0.0, 1.0);
        normal_distribution<> noise(0.0, mutationStrength);

        for (int i = 0; i < INPUT_SIZE; ++i) {
            for (int j = 0; j < HIDDEN_SIZE; ++j) {
                if (prob(gen) < mutationRate) child.weightsInputHidden[i][j] += noise(gen);
            }
        }
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            if (prob(gen) < mutationRate) child.weightsHiddenOutput[j] += noise(gen);
            if (prob(gen) < mutationRate) child.hiddenBias[j] += noise(gen);
        }
        if (prob(gen) < mutationRate) child.outputBias += noise(gen);
        return child;
    }

    void saveModel(const string& filename) const {
        ofstream out(filename, ios::binary);
        if (!out) return;
        for (int i = 0; i < INPUT_SIZE; ++i)
            out.write(reinterpret_cast<const char*>(weightsInputHidden[i].data()), HIDDEN_SIZE * sizeof(double));
        out.write(reinterpret_cast<const char*>(weightsHiddenOutput.data()), HIDDEN_SIZE * sizeof(double));
        out.write(reinterpret_cast<const char*>(hiddenBias.data()), HIDDEN_SIZE * sizeof(double));
        out.write(reinterpret_cast<const char*>(&outputBias), sizeof(double));
        out.close();
    }

    bool loadModel(const string& filename) {
        ifstream in(filename, ios::binary);
        if (!in) return false;
        for (int i = 0; i < INPUT_SIZE; ++i)
            in.read(reinterpret_cast<char*>(weightsInputHidden[i].data()), HIDDEN_SIZE * sizeof(double));
        in.read(reinterpret_cast<char*>(weightsHiddenOutput.data()), HIDDEN_SIZE * sizeof(double));
        in.read(reinterpret_cast<char*>(hiddenBias.data()), HIDDEN_SIZE * sizeof(double));
        in.read(reinterpret_cast<char*>(&outputBias), sizeof(double));
        in.close();
        return true;
    }

    double evaluateBoard(const ChessBoard& cb) const {
        vector<double> input(INPUT_SIZE, 0.0);
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                char ch = cb.board[r][c];
                if (ch == '.') continue;
                int pieceIdx = -1;
                switch (ch) {
                    case 'P': pieceIdx = 0; break; case 'N': pieceIdx = 1; break;
                    case 'B': pieceIdx = 2; break; case 'R': pieceIdx = 3; break;
                    case 'Q': pieceIdx = 4; break; case 'K': pieceIdx = 5; break;
                    case 'p': pieceIdx = 6; break; case 'n': pieceIdx = 7; break;
                    case 'b': pieceIdx = 8; break; case 'r': pieceIdx = 9; break;
                    case 'q': pieceIdx = 10; break; case 'k': pieceIdx = 11; break;
                }
                if (pieceIdx != -1) input[(pieceIdx * 64) + (r * 8 + c)] = 1.0;
            }
        }

        double outputSum = outputBias;
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            double sum = hiddenBias[j];
            for (int i = 0; i < INPUT_SIZE; ++i) {
                if (input[i] > 0.0) sum += input[i] * weightsInputHidden[i][j];
            }
            outputSum += tanh(sum) * weightsHiddenOutput[j];
        }
        // ผสมคะแนนจากโครงข่ายประสาทเทียม + มูลค่าตัวหมากพื้นฐานเล็กน้อยเพื่อให้ตัดสินใจกินหมากเป็น
        return outputSum + (cb.getMaterialScore() * 0.1);
    }

    // คิดและเลือกตาเดินที่ดีที่สุดจากกติกาจริง (ไม่อนุญาตให้รีเกมเอง)
    Move chooseBestMove(const ChessBoard& cb, mt19937& gen, double explorationNoise = 0.0) const {
        vector<Move> moves = cb.generateMoves();
        if (moves.empty()) return {-1, -1, -1, -1};

        Move bestMove = moves[0];
        double bestScore = cb.whiteTurn ? -1e9 : 1e9;
        normal_distribution<> noise(0.0, explorationNoise);

        for (const auto& m : moves) {
            ChessBoard nextBoard = cb;
            nextBoard.makeMove(m);
            double score = evaluateBoard(nextBoard);
            if (explorationNoise > 0.0) score += noise(gen);

            if (cb.whiteTurn) {
                if (score > bestScore) { bestScore = score; bestMove = m; }
            } else {
                if (score < bestScore) { bestScore = score; bestMove = m; }
            }
        }
        return bestMove;
    }
};

// ==========================================
// 4. ระบบแข่งขันหาผู้ชนะ (Match Arena)
// ==========================================
// คืนค่า: 1 = White ชนะ, -1 = Black ชนะ, 0 = เสมอ
int playMatch(const ChessAI& whiteAI, const ChessAI& blackAI, mt19937& gen, long long& gameCounter, long long& nextMilestone, bool streamLive) {
    ChessBoard board;
    int turnCount = 0;
    const int MAX_TURNS = 160; // ป้องกันเดินวนไม่จบ

    while (turnCount < MAX_TURNS) {
        int status = board.checkGameOver();
        if (status != 0) {
            if (status == 1) return 1;
            if (status == -1) return -1;
            // ถ้าครบ 50 ตาไม่มีการกิน ให้ตัดสินจากคะแนนตัวหมากที่เหลือ
            double mat = board.getMaterialScore();
            if (mat > 1.5) return 1;
            if (mat < -1.5) return -1;
            return 0;
        }

        // แชมป์และผู้ท้าชิงผลัดกันคิดเดินทีละตา
        Move chosen = board.whiteTurn 
            ? whiteAI.chooseBestMove(board, gen, 0.02) 
            : blackAI.chooseBestMove(board, gen, 0.02);

        if (chosen.fromR == -1) break;
        board.makeMove(chosen);
        turnCount++;

        // ส่งภาพขึ้นหน้าเว็บดูสด (slot_id = 1) ทุกๆ 4 ตาเดิน เพื่อให้คนดูเห็นตัวหมากขยับต่อเนื่อง
        if (streamLive && turnCount % 4 == 0) {
            vector<TrainingSample> liveFrame = {{1, board.toFEN(), whiteAI.evaluateBoard(board)}};
            bulkUpsertToSupabase(liveFrame);
            this_thread::sleep_for(chrono::milliseconds(400)); // หน่วงนิดนึงให้ตาคนดูมองทัน
        }
    }

    double finalMat = board.getMaterialScore();
    if (finalMat > 1.5) return 1;
    if (finalMat < -1.5) return -1;
    return 0;
}

int main() {
    curl_global_init(CURL_GLOBAL_ALL);
    mt19937 gen(random_device{}());

    ChessAI champion;
    if (!downloadWeightsFromSupabase(MODEL_FILE) || !champion.loadModel(MODEL_FILE)) {
        cout << "[System] No existing brain found. Initializing Generation 1 Champion..." << endl;
        champion.initRandom();
        champion.saveModel(MODEL_FILE);
        uploadWeightsToSupabase(MODEL_FILE);
    }

    long long totalMatches = 0;
    long long nextSaveMatch = 2; // บันทึกประวัติศาสตร์เกมที่ 2, 4, 16, 256...
    int generation = 1;

    cout << "[Arena] Starting Self-Play Evolution (Champion vs Challenger)..." << endl;

    while (true) {
        // โคลนแชมป์เก่าและกลายพันธุ์เล็กน้อยเกิดเป็น "ผู้ท้าชิง"
        ChessAI challenger = champion.createMutatedChild(gen, 0.08, 0.1);

        int challengerPoints = 0;

        // เกมที่ 1: ผู้ท้าชิง (ขาว) vs แชมป์เก่า (ดำ)
        totalMatches++;
        int res1 = playMatch(challenger, champion, gen, totalMatches, nextSaveMatch, true);
        if (res1 == 1) challengerPoints++;
        else if (res1 == -1) challengerPoints--;

        // บันทึกประวัติศาสตร์เมื่อถึงรอบยกกำลังสอง
        if (totalMatches == nextSaveMatch) {
            ChessBoard snapshot;
            bulkUpsertToSupabase({{totalMatches, snapshot.toFEN(), (double)generation}});
            if (nextSaveMatch <= 3000000000LL) nextSaveMatch *= nextSaveMatch;
        }

        // เกมที่ 2: สลับสี แชมป์เก่า (ขาว) vs ผู้ท้าชิง (ดำ) เพื่อความยุติธรรม
        totalMatches++;
        int res2 = playMatch(champion, challenger, gen, totalMatches, nextSaveMatch, false);
        if (res2 == -1) challengerPoints++;
        else if (res2 == 1) challengerPoints--;

        if (totalMatches == nextSaveMatch) {
            ChessBoard snapshot;
            bulkUpsertToSupabase({{totalMatches, snapshot.toFEN(), (double)generation}});
            if (nextSaveMatch <= 3000000000LL) nextSaveMatch *= nextSaveMatch;
        }

        // ตัดสินผู้ชนะของยกนี้: ถ้าผู้ท้าชิงทำคะแนนรวมชนะแชมป์เก่าได้
        if (challengerPoints > 0) {
            generation++;
            champion = challenger; // ผู้ท้าชิงขึ้นเป็นแชมป์คนใหม่!
            cout << "[VICTORY] Challenger defeated Champion! Promoted to Generation #" << generation << " (Match #" << totalMatches << ")" << endl;
            
            // บันทึกซอสใหม่ (Weights) ขึ้น Supabase ทันที
            champion.saveModel(MODEL_FILE);
            uploadWeightsToSupabase(MODEL_FILE);
        } else {
            cout << "[DEFENDED] Champion (Gen #" << generation << ") defended title at Match #" << totalMatches << endl;
        }
    }

    curl_global_cleanup();
    return 0;
}
