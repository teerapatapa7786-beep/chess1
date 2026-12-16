#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <fstream>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <curl/curl.h>

using namespace std;

// ==========================================
// การตั้งค่าระบบ & Supabase
// ==========================================
const string SUPABASE_URL = "https://gpitzmqazekwouyoaldf.supabase.co";
const string SUPABASE_KEY = "sb_publishable_l079aqke2WAMAPQHbp7Oxw_dApVVFGe";
const string BIN_DOWNLOAD_URL = SUPABASE_URL + "/storage/v1/object/public/ai-models/chess_ai_weights.bin";
const string BIN_UPLOAD_URL = SUPABASE_URL + "/storage/v1/object/ai-models/chess_ai_weights.bin";
const string BUFFER_REST_URL = SUPABASE_URL + "/rest/v1/chess_training_buffer?on_conflict=slot_id";

const int NUM_ARENAS = 250;
const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 128;
const int SEARCH_DEPTH = 2;          // คิดหลัก 2 ตา + Quiescence 2 ชั้น = มองลึก 4 ตาในจังหวะปะทะ
const int SECONDS_PER_GEN = 120;     // อัปเกรด Gen ใหม่ทุกๆ 2 นาที (120 วินาที)
const int GENS_PER_JOB = 12;         // เทรนต่อเนื่อง 12 Gen รวดต่อการกด Start 1 ครั้ง (รวม 24 นาที)

// ==========================================
// ตารางคะแนนยุทธศาสตร์ตำแหน่ง (Piece-Square Tables)
// ==========================================
const int PST_PAWN[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
    60, 60, 60, 65, 65, 60, 60, 60,
    15, 15, 25, 35, 35, 25, 15, 15,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 22, 22,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0
};

const int PST_KNIGHT[64] = {
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 12, 12, 10,  0,-30,
   -30,  5, 12, 18, 18, 12,  5,-30,
   -30,  0, 15, 18, 18, 15,  0,-30,
   -30,  5, 12, 15, 15, 12,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50
};

const int PST_BISHOP[64] = {
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  8,  8,  5,  0,-10,
   -10,  2,  8, 10, 10,  8,  2,-10,
   -10,  5, 10, 10, 10, 10,  5,-10,
   -10, 10, 12, 10, 10, 12, 10,-10,
   -10,  8,  0,  0,  0,  0,  8,-10,
   -20,-10,-10,-10,-10,-10,-10,-20
};

const int PST_QUEEN[64] = {
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  2,  2,  2,  2,  0,-10,
    -5,  0,  2,  4,  4,  2,  0, -5,
     0,  0,  2,  4,  4,  2,  0, -5,
   -10,  2,  2,  2,  2,  2,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10,  5,  5,-10,-10,-20
};

const int PST_KING[64] = {
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 35, 10,  0,  0, 10, 35, 20
};

// ==========================================
// โครงสร้างสมอง AI (768 -> 128 -> Output) + Meta 16 Bytes
// ==========================================
struct Brain {
    double weightsIH[INPUT_SIZE * HIDDEN_SIZE];
    double weightsHO[HIDDEN_SIZE];
    double hiddenBias[HIDDEN_SIZE];
    double outputBias;
    int32_t gen;
    int32_t magic;
    int64_t totalGames;

    Brain() : outputBias(0.0), gen(1), magic(20261216), totalGames(0) {
        memset(weightsIH, 0, sizeof(weightsIH));
        memset(weightsHO, 0, sizeof(weightsHO));
        memset(hiddenBias, 0, sizeof(hiddenBias));
    }

    void randomize(mt19937& rng) {
        uniform_real_distribution<double> dist(-0.15, 0.15);
        for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i++) weightsIH[i] = dist(rng);
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            weightsHO[j] = dist(rng);
            hiddenBias[j] = 0.0;
        }
        outputBias = 0.0;
        gen = 1;
        magic = 20261216;
        totalGames = 0;
    }

    void mutate(mt19937& rng, double rate = 0.03, double strength = 0.025) {
        uniform_real_distribution<double> prob(0.0, 1.0);
        normal_distribution<double> noise(0.0, strength);
        for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i++) {
            if (prob(rng) < rate) weightsIH[i] += noise(rng);
        }
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            if (prob(rng) < rate * 2.0) weightsHO[j] += noise(rng);
            if (prob(rng) < rate * 2.0) hiddenBias[j] += noise(rng);
        }
        if (prob(rng) < 0.15) outputBias += noise(rng);
    }

    void trainFromSearch(const int* feats, int featCount, double targetEval, double lr = 0.0012) {
        double hiddenAct[HIDDEN_SIZE];
        double pred = outputBias;

        for (int j = 0; j < HIDDEN_SIZE; j++) {
            double sum = hiddenBias[j];
            for (int k = 0; k < featCount; k++) sum += weightsIH[feats[k] * HIDDEN_SIZE + j];
            double x = max(-3.0, min(3.0, sum));
            double x2 = x * x;
            hiddenAct[j] = x * (27.0 + x2) / (27.0 + 9.0 * x2);
            pred += hiddenAct[j] * weightsHO[j];
        }

        double error = max(-2.0, min(2.0, targetEval - pred));
        outputBias += lr * error;

        for (int j = 0; j < HIDDEN_SIZE; j++) {
            double dHidden = error * weightsHO[j] * (1.0 - hiddenAct[j] * hiddenAct[j]);
            weightsHO[j] += lr * error * hiddenAct[j];
            hiddenBias[j] += lr * dHidden;
            for (int k = 0; k < featCount; k++) {
                weightsIH[feats[k] * HIDDEN_SIZE + j] += lr * dHidden;
            }
        }
    }

    bool saveToFile(const string& filename) const {
        ofstream out(filename, ios::binary | ios::trunc);
        if (!out) return false;
        int32_t saveGen = max(1, gen);
        int32_t saveMagic = 20261216;
        out.write(reinterpret_cast<const char*>(weightsIH), sizeof(weightsIH));
        out.write(reinterpret_cast<const char*>(weightsHO), sizeof(weightsHO));
        out.write(reinterpret_cast<const char*>(hiddenBias), sizeof(hiddenBias));
        out.write(reinterpret_cast<const char*>(&outputBias), sizeof(outputBias));
        out.write(reinterpret_cast<const char*>(&saveGen), sizeof(saveGen));
        out.write(reinterpret_cast<const char*>(&saveMagic), sizeof(saveMagic));
        out.write(reinterpret_cast<const char*>(&totalGames), sizeof(totalGames));
        out.flush();
        return out.good();
    }

    bool loadFromFile(const string& filename) {
        ifstream in(filename, ios::binary);
        if (!in) return false;
        in.seekg(0, ios::end);
        size_t fileSize = in.tellg();
        in.seekg(0, ios::beg);

        size_t weightsSize = sizeof(weightsIH) + sizeof(weightsHO) + sizeof(hiddenBias) + sizeof(outputBias);
        if (fileSize < weightsSize) {
            cerr << "[Load Error] File too small: " << fileSize << " bytes" << endl;
            return false;
        }

        in.read(reinterpret_cast<char*>(weightsIH), sizeof(weightsIH));
        in.read(reinterpret_cast<char*>(weightsHO), sizeof(weightsHO));
        in.read(reinterpret_cast<char*>(hiddenBias), sizeof(hiddenBias));
        in.read(reinterpret_cast<char*>(&outputBias), sizeof(outputBias));

        if (fileSize >= weightsSize + 16) {
            int32_t loadedGen = 1;
            int32_t loadedMagic = 0;
            int64_t loadedGames = 0;
            in.read(reinterpret_cast<char*>(&loadedGen), sizeof(loadedGen));
            in.read(reinterpret_cast<char*>(&loadedMagic), sizeof(loadedMagic));
            in.read(reinterpret_cast<char*>(&loadedGames), sizeof(loadedGames));

            gen = (loadedGen >= 1 && loadedGen < 1000000) ? loadedGen : 1;
            magic = 20261216;
            totalGames = (loadedGames >= 0) ? loadedGames : 0;
        } else {
            gen = 1;
            totalGames = 0;
        }
        return true;
    }
};

// ==========================================
// เอนจินหมากรุกความเร็วสูง
// ==========================================
struct Move {
    int r1, c1, r2, c2;
    char promo;
    bool isCapture;
    int scoreGuess;
};

struct Board {
    char grid[8][8];
    bool whiteTurn;
    bool wCastleK, wCastleQ, bCastleK, bCastleQ;
    int halfMoveClock;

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
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                grid[r][c] = init[r][c];
        whiteTurn = true;
        wCastleK = wCastleQ = bCastleK = bCastleQ = true;
        halfMoveClock = 0;
    }

    string toFEN() const {
        string fen = "";
        for (int r = 0; r < 8; r++) {
            int empty = 0;
            for (int c = 0; c < 8; c++) {
                if (grid[r][c] == '.') empty++;
                else {
                    if (empty > 0) { fen += to_string(empty); empty = 0; }
                    fen += grid[r][c];
                }
            }
            if (empty > 0) fen += to_string(empty);
            if (r < 7) fen += "/";
        }
        fen += (whiteTurn ? " w " : " b ");
        string cast = "";
        if (wCastleK) cast += "K";
        if (wCastleQ) cast += "Q";
        if (bCastleK) cast += "k";
        if (bCastleQ) cast += "q";
        fen += (cast.empty() ? "-" : cast) + " - 0 1";
        return fen;
    }

    static inline bool isWhitePiece(char p) { return p >= 'A' && p <= 'Z'; }
    static inline bool isBlackPiece(char p) { return p >= 'a' && p <= 'z'; }
    static inline bool inBounds(int r, int c) { return r >= 0 && r < 8 && c >= 0 && c < 8; }

    static inline int pieceValue(char p) {
        switch (toupper(p)) {
            case 'P': return 100;
            case 'N': return 310;
            case 'B': return 330;
            case 'R': return 500;
            case 'Q': return 900;
            case 'K': return 10000;
            default: return 0;
        }
    }

    bool isSquareAttacked(int tr, int tc, bool byWhite) const {
        int pDir = byWhite ? 1 : -1;
        char pawn = byWhite ? 'P' : 'p';
        if (inBounds(tr + pDir, tc - 1) && grid[tr + pDir][tc - 1] == pawn) return true;
        if (inBounds(tr + pDir, tc + 1) && grid[tr + pDir][tc + 1] == pawn) return true;

        const int nr[8] = {-2,-2,-1,-1,1,1,2,2};
        const int nc[8] = {-1,1,-2,2,-2,2,-1,1};
        char knight = byWhite ? 'N' : 'n';
        for (int i = 0; i < 8; i++) {
            int r = tr + nr[i], c = tc + nc[i];
            if (inBounds(r, c) && grid[r][c] == knight) return true;
        }

        char king = byWhite ? 'K' : 'k';
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                if (dr == 0 && dc == 0) continue;
                int r = tr + dr, c = tc + dc;
                if (inBounds(r, c) && grid[r][c] == king) return true;
            }
        }

        const int sr[4] = {-1, 1, 0, 0};
        const int sc[4] = {0, 0, -1, 1};
        char rook = byWhite ? 'R' : 'r';
        char queen = byWhite ? 'Q' : 'q';
        for (int d = 0; d < 4; d++) {
            int r = tr + sr[d], c = tc + sc[d];
            while (inBounds(r, c)) {
                char p = grid[r][c];
                if (p != '.') {
                    if (p == rook || p == queen) return true;
                    break;
                }
                r += sr[d]; c += sc[d];
            }
        }

        const int dr[4] = {-1, -1, 1, 1};
        const int dc[4] = {-1, 1, -1, 1};
        char bishop = byWhite ? 'B' : 'b';
        for (int d = 0; d < 4; d++) {
            int r = tr + dr[d], c = tc + dc[d];
            while (inBounds(r, c)) {
                char p = grid[r][c];
                if (p != '.') {
                    if (p == bishop || p == queen) return true;
                    break;
                }
                r += dr[d]; c += dc[d];
            }
        }
        return false;
    }

    bool isInCheck(bool whiteKing) const {
        char k = whiteKing ? 'K' : 'k';
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                if (grid[r][c] == k)
                    return isSquareAttacked(r, c, !whiteKing);
        return true;
    }

    void makeMove(const Move& m) {
        char p = grid[m.r1][m.c1];
        char cap = grid[m.r2][m.c2];
        if (toupper(p) == 'P' || cap != '.') halfMoveClock = 0;
        else halfMoveClock++;

        if (p == 'K') {
            wCastleK = wCastleQ = false;
            if (m.c1 == 4 && m.c2 == 6) { grid[7][5] = 'R'; grid[7][7] = '.'; }
            if (m.c1 == 4 && m.c2 == 2) { grid[7][3] = 'R'; grid[7][0] = '.'; }
        } else if (p == 'k') {
            bCastleK = bCastleQ = false;
            if (m.c1 == 4 && m.c2 == 6) { grid[0][5] = 'r'; grid[0][7] = '.'; }
            if (m.c1 == 4 && m.c2 == 2) { grid[0][3] = 'r'; grid[0][0] = '.'; }
        }
        if (m.r1 == 7 && m.c1 == 0) wCastleQ = false;
        if (m.r1 == 7 && m.c1 == 7) wCastleK = false;
        if (m.r1 == 0 && m.c1 == 0) bCastleQ = false;
        if (m.r1 == 0 && m.c1 == 7) bCastleK = false;

        grid[m.r2][m.c2] = (m.promo != 0) ? m.promo : p;
        grid[m.r1][m.c1] = '.';
        whiteTurn = !whiteTurn;
    }

    vector<Move> generateLegalMoves(bool capturesOnly = false) const {
        vector<Move> pseudo;
        pseudo.reserve(36);

        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                char p = grid[r][c];
                if (p == '.') continue;
                if (whiteTurn && !isWhitePiece(p)) continue;
                if (!whiteTurn && !isBlackPiece(p)) continue;

                char up = toupper(p);
                auto addMove = [&](int r2, int c2, char promo = 0) {
                    char target = grid[r2][c2];
                    bool cap = (target != '.');
                    if (cap) {
                        if (whiteTurn && isWhitePiece(target)) return;
                        if (!whiteTurn && isBlackPiece(target)) return;
                    }
                    if (capturesOnly && !cap && promo == 0) return;

                    int guess = (cap ? pieceValue(target) * 12 - pieceValue(p) : 0) + (promo ? 900 : 0);
                    pseudo.push_back({r, c, r2, c2, promo, cap || promo != 0, guess});
                };

                if (up == 'P') {
                    int dir = whiteTurn ? -1 : 1;
                    int startRow = whiteTurn ? 6 : 1;
                    int promoRow = whiteTurn ? 0 : 7;
                    char qChar = whiteTurn ? 'Q' : 'q';

                    if (inBounds(r + dir, c) && grid[r + dir][c] == '.') {
                        if (r + dir == promoRow) addMove(r + dir, c, qChar);
                        else if (!capturesOnly) {
                            addMove(r + dir, c);
                            if (r == startRow && grid[r + 2 * dir][c] == '.') addMove(r + 2 * dir, c);
                        }
                    }
                    for (int dc : {-1, 1}) {
                        if (inBounds(r + dir, c + dc)) {
                            char t = grid[r + dir][c + dc];
                            if (t != '.' && ((whiteTurn && isBlackPiece(t)) || (!whiteTurn && isWhitePiece(t)))) {
                                if (r + dir == promoRow) addMove(r + dir, c + dc, qChar);
                                else addMove(r + dir, c + dc);
                            }
                        }
                    }
                } else if (up == 'N') {
                    const int nr[8] = {-2,-2,-1,-1,1,1,2,2};
                    const int nc[8] = {-1,1,-2,2,-2,2,-1,1};
                    for (int i = 0; i < 8; i++)
                        if (inBounds(r + nr[i], c + nc[i])) addMove(r + nr[i], c + nc[i]);
                } else if (up == 'K') {
                    for (int dr = -1; dr <= 1; dr++)
                        for (int dc = -1; dc <= 1; dc++)
                            if ((dr != 0 || dc != 0) && inBounds(r + dr, c + dc)) addMove(r + dr, c + dc);

                    if (!capturesOnly) {
                        if (whiteTurn && r == 7 && c == 4 && !isInCheck(true)) {
                            if (wCastleK && grid[7][5] == '.' && grid[7][6] == '.' && grid[7][7] == 'R' &&
                                !isSquareAttacked(7, 5, false) && !isSquareAttacked(7, 6, false))
                                pseudo.push_back({7, 4, 7, 6, 0, false, 300});
                            if (wCastleQ && grid[7][3] == '.' && grid[7][2] == '.' && grid[7][1] == '.' && grid[7][0] == 'R' &&
                                !isSquareAttacked(7, 3, false) && !isSquareAttacked(7, 2, false))
                                pseudo.push_back({7, 4, 7, 2, 0, false, 250});
                        } else if (!whiteTurn && r == 0 && c == 4 && !isInCheck(false)) {
                            if (bCastleK && grid[0][5] == '.' && grid[0][6] == '.' && grid[0][7] == 'r' &&
                                !isSquareAttacked(0, 5, true) && !isSquareAttacked(0, 6, true))
                                pseudo.push_back({0, 4, 0, 6, 0, false, 300});
                            if (bCastleQ && grid[0][3] == '.' && grid[0][2] == '.' && grid[0][1] == '.' && grid[0][0] == 'r' &&
                                !isSquareAttacked(0, 3, true) && !isSquareAttacked(0, 2, true))
                                pseudo.push_back({0, 4, 0, 2, 0, false, 250});
                        }
                    }
                } else {
                    const int dirs[8][2] = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
                    int startD = (up == 'B') ? 4 : 0;
                    int endD = (up == 'R') ? 4 : 8;
                    for (int d = startD; d < endD; d++) {
                        int r2 = r + dirs[d][0], c2 = c + dirs[d][1];
                        while (inBounds(r2, c2)) {
                            char t = grid[r2][c2];
                            if (t == '.') {
                                if (!capturesOnly) addMove(r2, c2);
                            } else {
                                if ((whiteTurn && isBlackPiece(t)) || (!whiteTurn && isWhitePiece(t))) addMove(r2, c2);
                                break;
                            }
                            r2 += dirs[d][0]; c2 += dirs[d][1];
                        }
                    }
                }
            }
        }

        vector<Move> legal;
        legal.reserve(pseudo.size());
        for (const auto& m : pseudo) {
            Board copy = *this;
            copy.makeMove(m);
            if (!copy.isInCheck(whiteTurn)) legal.push_back(m);
        }

        sort(legal.begin(), legal.end(), [](const Move& a, const Move& b) {
            return a.scoreGuess > b.scoreGuess;
        });
        return legal;
    }
};

// ==========================================
// ฟังก์ชันประเมินกระดาน: วินัยต้นเกม + สัญชาตญาณปิดเกม (Mop-up)
// ==========================================
inline double fastTanh(double x) {
    if (x < -3.0) return -1.0;
    if (x > 3.0) return 1.0;
    double x2 = x * x;
    return x * (27.0 + x2) / (27.0 + 9.0 * x2);
}

int pieceToPlane(char p) {
    switch (p) {
        case 'P': return 0; case 'N': return 1; case 'B': return 2;
        case 'R': return 3; case 'Q': return 4; case 'K': return 5;
        case 'p': return 6; case 'n': return 7; case 'b': return 8;
        case 'r': return 9; case 'q': return 10; case 'k': return 11;
        default: return -1;
    }
}

int extractBoardFeatures(const Board& b, int* feats, double& strategicScoreOut) {
    int featCount = 0;
    double wMat = 0.0, bMat = 0.0;
    double pos = 0.0;

    int wKr = 7, wKc = 4, bKr = 0, bKc = 4;
    int wUndevelopedMinors = 0, bUndevelopedMinors = 0;
    bool wQueenOut = false, bQueenOut = false;

    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            char p = b.grid[r][c];
            if (p == '.') continue;
            int sq = r * 8 + c;
            int plane = pieceToPlane(p);
            if (plane >= 0) feats[featCount++] = plane * 64 + sq;

            bool isW = Board::isWhitePiece(p);
            int pstIdx = isW ? sq : ((7 - r) * 8 + c);
            char up = toupper(p);

            if (up == 'K') {
                if (isW) { wKr = r; wKc = c; }
                else { bKr = r; bKc = c; }
            } else {
                double val = Board::pieceValue(p) / 100.0;
                if (isW) wMat += val;
                else bMat += val;
            }

            if (isW) {
                if (r == 7 && (p == 'N' || p == 'B')) wUndevelopedMinors++;
                if (p == 'Q' && r < 6) wQueenOut = true;
            } else {
                if (r == 0 && (p == 'n' || p == 'b')) bUndevelopedMinors++;
                if (p == 'q' && r > 1) bQueenOut = true;
            }

            int pBonus = 0;
            if (up == 'P') pBonus = PST_PAWN[pstIdx];
            else if (up == 'N') pBonus = PST_KNIGHT[pstIdx];
            else if (up == 'B') pBonus = PST_BISHOP[pstIdx];
            else if (up == 'Q') pBonus = PST_QUEEN[pstIdx];
            else if (up == 'K') {
                bool isEndgame = (wMat + bMat) <= 18.0;
                pBonus = isEndgame ? 0 : PST_KING[pstIdx];
            }
            pos += isW ? (pBonus / 100.0) : -(pBonus / 100.0);
        }
    }

    if (wQueenOut && wUndevelopedMinors >= 2) pos -= 0.45 * wUndevelopedMinors;
    if (bQueenOut && bUndevelopedMinors >= 2) pos += 0.45 * bUndevelopedMinors;

    double matDiff = wMat - bMat;
    double mopUpBonus = 0.0;

    if (matDiff >= 3.0 && bMat <= 4.0) {
        double bCenterDist = abs(bKr - 3.5) + abs(bKc - 3.5);
        double kingDist = abs(wKr - bKr) + abs(wKc - bKc);
        mopUpBonus += (bCenterDist * 0.45) + ((14.0 - kingDist) * 0.25);
        if (b.isInCheck(false)) mopUpBonus += 0.60;
    } else if (matDiff <= -3.0 && wMat <= 4.0) {
        double wCenterDist = abs(wKr - 3.5) + abs(wKc - 3.5);
        double kingDist = abs(wKr - bKr) + abs(wKc - bKc);
        mopUpBonus -= (wCenterDist * 0.45) + ((14.0 - kingDist) * 0.25);
        if (b.isInCheck(true)) mopUpBonus -= 0.60;
    }

    strategicScoreOut = matDiff + (pos * 0.35) + mopUpBonus;
    return featCount;
}

double evaluatePosition(const Board& b, const Brain& brain) {
    int feats[32];
    double strategicScore = 0.0;
    int featCount = extractBoardFeatures(b, feats, strategicScore);

    double out = brain.outputBias;
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        double sum = brain.hiddenBias[j];
        for (int k = 0; k < featCount; k++) {
            sum += brain.weightsIH[feats[k] * HIDDEN_SIZE + j];
        }
        out += fastTanh(sum) * brain.weightsHO[j];
    }

    return (out * 0.45) + (strategicScore * 0.60);
}

double quiescenceSearch(const Board& b, double alpha, double beta, bool maximizingWhite, const Brain& brain, int qDepth = 0) {
    double standPat = evaluatePosition(b, brain);
    if (qDepth >= 2) return standPat;

    if (maximizingWhite) {
        if (standPat >= beta) return beta;
        if (standPat > alpha) alpha = standPat;

        vector<Move> captures = b.generateLegalMoves(true);
        for (const auto& m : captures) {
            Board next = b;
            next.makeMove(m);
            double score = quiescenceSearch(next, alpha, beta, false, brain, qDepth + 1);
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    } else {
        if (standPat <= alpha) return alpha;
        if (standPat < beta) beta = standPat;

        vector<Move> captures = b.generateLegalMoves(true);
        for (const auto& m : captures) {
            Board next = b;
            next.makeMove(m);
            double score = quiescenceSearch(next, alpha, beta, true, brain, qDepth + 1);
            if (score <= alpha) return alpha;
            if (score < beta) beta = score;
        }
        return beta;
    }
}

double minimaxSearch(const Board& b, int depth, double alpha, double beta, bool maximizingWhite, const Brain& brain) {
    if (depth == 0) {
        return quiescenceSearch(b, alpha, beta, maximizingWhite, brain, 0);
    }

    vector<Move> moves = b.generateLegalMoves(false);
    if (moves.empty()) {
        if (b.isInCheck(b.whiteTurn)) {
            return b.whiteTurn ? (-999.0 - depth) : (999.0 + depth);
        }
        return 0.0;
    }

    if (maximizingWhite) {
        double maxEval = -1e9;
        for (const auto& m : moves) {
            Board next = b;
            next.makeMove(m);
            double ev = minimaxSearch(next, depth - 1, alpha, beta, false, brain);
            if (ev > maxEval) maxEval = ev;
            if (ev > alpha) alpha = ev;
            if (beta <= alpha) break;
        }
        return maxEval;
    } else {
        double minEval = 1e9;
        for (const auto& m : moves) {
            Board next = b;
            next.makeMove(m);
            double ev = minimaxSearch(next, depth - 1, alpha, beta, true, brain);
            if (ev < minEval) minEval = ev;
            if (ev < beta) beta = ev;
            if (beta <= alpha) break;
        }
        return minEval;
    }
}

Move choosePlannedMove(const Board& b, const Brain& brain, mt19937& rng, double& outSearchScore, double epsilon = 0.05) {
    vector<Move> moves = b.generateLegalMoves(false);
    if (moves.empty()) return {-1, -1, -1, -1, 0, false, 0};

    uniform_real_distribution<double> prob(0.0, 1.0);
    if (prob(rng) < epsilon && moves.size() > 1) {
        uniform_int_distribution<size_t> pick(0, min<size_t>(moves.size() - 1, 3));
        Move chosen = moves[pick(rng)];
        Board next = b;
        next.makeMove(chosen);
        outSearchScore = evaluatePosition(next, brain);
        return chosen;
    }

    Move bestMove = moves[0];
    double bestScore = b.whiteTurn ? -1e9 : 1e9;
    double alpha = -1e9, beta = 1e9;

    for (const auto& m : moves) {
        Board next = b;
        next.makeMove(m);
        double sc = minimaxSearch(next, SEARCH_DEPTH - 1, alpha, beta, !b.whiteTurn, brain);

        if (b.whiteTurn) {
            if (sc > bestScore) { bestScore = sc; bestMove = m; }
            if (sc > alpha) alpha = sc;
        } else {
            if (sc < bestScore) { bestScore = sc; bestMove = m; }
            if (sc < beta) beta = sc;
        }
    }
    outSearchScore = bestScore;
    return bestMove;
}

// ==========================================
// ระบบเชื่อมต่อ Supabase (CURL - ดาวน์โหลด & อัปโหลด .bin)
// ==========================================
size_t writeFileCallback(void* ptr, size_t size, size_t nmemb, FILE* stream) {
    return fwrite(ptr, size, nmemb, stream);
}

size_t discardResponseCallback(void* ptr, size_t size, size_t nmemb, string* data) {
    data->append((char*)ptr, size * nmemb);
    return size * nmemb;
}

bool downloadWeightsFromSupabase(const string& localPath) {
    CURL* curl = curl_easy_init();
    if (!curl) return false;
    FILE* fp = fopen(localPath.c_str(), "wb");
    if (!fp) { curl_easy_cleanup(curl); return false; }

    string url = BIN_DOWNLOAD_URL + "?t=" + to_string(time(nullptr));
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeFileCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    fclose(fp);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK || httpCode != 200) {
        cout << "[Cloud Download] No existing .bin found (HTTP " << httpCode << ")" << endl;
        return false;
    }
    return true;
}

bool uploadWeightsToSupabase(const string& localPath) {
    ifstream in(localPath, ios::binary);
    if (!in) return false;
    vector<char> buf((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());

    CURL* curl = curl_easy_init();
    if (!curl) return false;

    string respBody;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, "Content-Type: application/octet-stream");
    headers = curl_slist_append(headers, "x-upsert: true");
    headers = curl_slist_append(headers, "Cache-Control: max-age=0");

    curl_easy_setopt(curl, CURLOPT_URL, BIN_UPLOAD_URL.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, buf.data());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, buf.size());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, discardResponseCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &respBody);

    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    if (res != CURLE_OK || (httpCode != 200 && httpCode != 201)) {
        cerr << "[Upload .bin Error] HTTP " << httpCode << " | Resp: " << respBody << endl;
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return (res == CURLE_OK && (httpCode == 200 || httpCode == 201));
}

void pushArenaUpdateBatch(const string& jsonPayload) {
    CURL* curl = curl_easy_init();
    if (!curl) return;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Prefer: resolution=merge-duplicates,return=minimal");

    curl_easy_setopt(curl, CURLOPT_URL, BUFFER_REST_URL.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, jsonPayload.c_str());
    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    if (res != CURLE_OK || (httpCode != 200 && httpCode != 201 && httpCode != 204)) {
        cerr << "[Supabase Error] HTTP " << httpCode << endl;
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

// ==========================================
// Main Loop: เทรนต่อเนื่องหลาย Gen + บันทึกข้ามรอบชัวร์ 100%
// ==========================================
struct ArenaInstance {
    Board board;
    int ply = 0;
    bool challengerIsWhite = true;
};

int main() {
    curl_global_init(CURL_GLOBAL_ALL);
    mt19937 mainRng(random_device{}());

    Brain championBrain;
    const string localBin = "chess_ai_weights.bin";

    if (downloadWeightsFromSupabase(localBin) && championBrain.loadFromFile(localBin)) {
        cout << "[Cloud] Loaded Champion Gen #" << championBrain.gen
             << " | Total Games: " << championBrain.totalGames << endl;
    } else if (championBrain.loadFromFile(localBin)) {
        cout << "[Local] Loaded Gen #" << championBrain.gen << endl;
    } else {
        championBrain.randomize(mainRng);
        championBrain.saveToFile(localBin);
        cout << "[Init] Created new Gen #1 Brain -> Uploading initial .bin..." << endl;
        uploadWeightsToSupabase(localBin);
    }

    atomic<int64_t> gamesPlayed(championBrain.totalGames);
    int numWorkers = max(4, min(16, (int)thread::hardware_concurrency() * 2));

    for (int cycle = 0; cycle < GENS_PER_JOB; cycle++) {
        vector<Brain> challengers(NUM_ARENAS, championBrain);
        for (int i = 1; i < NUM_ARENAS; i++) {
            mt19937 tRng(mainRng() + i * 1337 + cycle * 97);
            challengers[i].mutate(tRng, 0.03, 0.025);
        }

        vector<ArenaInstance> arenas(NUM_ARENAS);
        vector<int> arenaScores(NUM_ARENAS, 0);
        vector<string> latestFens(NUM_ARENAS);
        vector<double> latestEvals(NUM_ARENAS, 0.0);
        mutex stateMutex;

        for (int i = 0; i < NUM_ARENAS; i++) {
            arenas[i].board.reset();
            arenas[i].ply = 0;
            arenas[i].challengerIsWhite = (i % 2 == 0);
            latestFens[i] = arenas[i].board.toFEN();
        }

        auto startTime = chrono::steady_clock::now();
        cout << "[Cycle " << (cycle + 1) << "/" << GENS_PER_JOB << "] Training Gen #" << championBrain.gen << " for " << SECONDS_PER_GEN << "s..." << endl;

        vector<thread> workers;
        for (int w = 0; w < numWorkers; w++) {
            workers.emplace_back([&, w]() {
                mt19937 rng(random_device{}() + w * 7919 + cycle * 31);
                int feats[32];
                double dummyMat = 0.0;

                while (true) {
                    auto now = chrono::steady_clock::now();
                    if (chrono::duration_cast<chrono::seconds>(now - startTime).count() >= SECONDS_PER_GEN) break;

                    for (int id = w; id < NUM_ARENAS; id += numWorkers) {
                        if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - startTime).count() >= SECONDS_PER_GEN) break;

                        ArenaInstance& ar = arenas[id];
                        bool isChallengerTurn = (ar.board.whiteTurn == ar.challengerIsWhite);
                        Brain& activeBrain = isChallengerTurn ? challengers[id] : championBrain;

                        double deepEval = 0.0;
                        Move m = choosePlannedMove(ar.board, activeBrain, rng, deepEval, 0.05);

                        bool gameEnded = false;
                        int resultPoints = 0;

                        if (m.r1 == -1 || ar.ply >= 120 || ar.board.halfMoveClock >= 50) {
                            gameEnded = true;
                            if (m.r1 == -1 && ar.board.isInCheck(ar.board.whiteTurn)) {
                                bool whiteWon = !ar.board.whiteTurn;
                                resultPoints = (whiteWon == ar.challengerIsWhite) ? 6 : -4;
                            } else {
                                double finalEv = evaluatePosition(ar.board, championBrain);
                                if (ar.challengerIsWhite && finalEv > 4.0) resultPoints = -1;
                                else if (!ar.challengerIsWhite && finalEv < -4.0) resultPoints = -1;
                                else if (ar.challengerIsWhite && finalEv > 1.2) resultPoints = 1;
                                else if (!ar.challengerIsWhite && finalEv < -1.2) resultPoints = 1;
                            }
                        } else {
                            ar.board.makeMove(m);
                            ar.ply++;

                            if (isChallengerTurn && id > 0 && abs(deepEval) < 50.0) {
                                int fCnt = extractBoardFeatures(ar.board, feats, dummyMat);
                                challengers[id].trainFromSearch(feats, fCnt, deepEval, 0.001);
                            }
                        }

                        {
                            lock_guard<mutex> lock(stateMutex);
                            if (gameEnded) {
                                arenaScores[id] += resultPoints;
                                gamesPlayed++;
                                ar.board.reset();
                                ar.ply = 0;
                                ar.challengerIsWhite = !ar.challengerIsWhite;
                            }
                            latestFens[id] = ar.board.toFEN();
                            latestEvals[id] = deepEval;
                        }
                    }
                }
            });
        }

        thread reporter([&]() {
            this_thread::sleep_for(chrono::milliseconds(300));
            while (true) {
                auto now = chrono::steady_clock::now();
                if (chrono::duration_cast<chrono::seconds>(now - startTime).count() >= SECONDS_PER_GEN) break;

                string json = "[";
                int64_t curGames = gamesPlayed.load();
                {
                    lock_guard<mutex> lock(stateMutex);
                    for (int i = 0; i < NUM_ARENAS; i++) {
                        if (latestFens[i].empty()) continue;
                        if (json.size() > 1) json += ",";
                        json += "{\"slot_id\":" + to_string(i + 1) +
                                ",\"fen\":\"" + latestFens[i] + " |G:" + to_string(championBrain.gen) + "|M:" + to_string(curGames) + "\"" +
                                ",\"score\":" + to_string(latestEvals[i]) + "}";
                    }
                }
                json += "]";
                if (json.size() > 5) pushArenaUpdateBatch(json);
                this_thread::sleep_for(chrono::milliseconds(900));
            }
        });

        for (auto& t : workers) t.join();
        reporter.join();

        // Top-10 Elitism Crossover
        vector<int> ranked(NUM_ARENAS);
        for (int i = 0; i < NUM_ARENAS; i++) ranked[i] = i;
        sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return arenaScores[a] > arenaScores[b];
        });

        int topK = 10;
        Brain nextGenBrain;
        nextGenBrain.gen = championBrain.gen + 1;
        nextGenBrain.magic = 20261216;
        nextGenBrain.totalGames = gamesPlayed.load();

        double totalWeight = 0.0;
        for (int k = 0; k < topK; k++) {
            double w = (topK - k);
            totalWeight += w;
            const Brain& elite = challengers[ranked[k]];
            for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i++) nextGenBrain.weightsIH[i] += elite.weightsIH[i] * w;
            for (int j = 0; j < HIDDEN_SIZE; j++) {
                nextGenBrain.weightsHO[j] += elite.weightsHO[j] * w;
                nextGenBrain.hiddenBias[j] += elite.hiddenBias[j] * w;
            }
            nextGenBrain.outputBias += elite.outputBias * w;
        }

        for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i++) nextGenBrain.weightsIH[i] /= totalWeight;
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            nextGenBrain.weightsHO[j] /= totalWeight;
            nextGenBrain.hiddenBias[j] /= totalWeight;
        }
        nextGenBrain.outputBias /= totalWeight;

        championBrain = nextGenBrain;
        championBrain.saveToFile(localBin);
        if (uploadWeightsToSupabase(localBin)) {
            cout << "[Evolution] Promoted & Uploaded Gen #" << championBrain.gen
                 << " (" << championBrain.totalGames << " games)!" << endl;
        }
    }

    curl_global_cleanup();
    return 0;
}
