#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <ctime>
#include <chrono>
#include <cstdint>
#include <curl/curl.h>

using namespace std;

const string SUPABASE_URL = "https://gpitzmqazekwouyoaldf.supabase.co";
const string SUPABASE_KEY = "sb_publishable_l079aqke2WAMAPQHbp7Oxw_dApVVFGe";
const string BIN_DOWNLOAD_URL = SUPABASE_URL + "/storage/v1/object/public/ai-models/chess_ai_weights.bin";
const string BIN_UPLOAD_URL = SUPABASE_URL + "/storage/v1/object/public/ai-models/chess_ai_weights.bin";

const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 128;
const double INF_SCORE = 100000.0;
const double MATE_SCORE = 90000.0;

int OPTION_MULTIPV = 1;
bool OPTION_PONDER = false;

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

const int PST_ROOK[64] = {
    10, 15, 15, 15, 15, 15, 15, 10,
    25, 30, 30, 30, 30, 30, 30, 25,
     0,  5,  5,  5,  5,  5,  5,  0,
     0,  5,  5,  5,  5,  5,  5,  0,
     0,  5,  5,  5,  5,  5,  5,  0,
     0,  5,  5,  5,  5,  5,  5,  0,
     0,  5,  5,  5,  5,  5,  5,  0,
   -10,  0,  5, 10, 10,  5,  0,-10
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

    void trainFromSearch(const int* feats, int featCount, double targetEval, double lr = 0.0015) {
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
        if (fileSize < weightsSize) return false;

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
            if (loadedGen >= gen) {
                gen = loadedGen;
                totalGames = max(totalGames, loadedGames);
            }
            magic = 20261216;
        }
        return true;
    }
};

struct Move {
    int r1, c1, r2, c2;
    char promo;
    bool isCapture;
    int scoreGuess;

    Move() : r1(-1), c1(-1), r2(-1), c2(-1), promo(0), isCapture(false), scoreGuess(0) {}
    Move(int _r1, int _c1, int _r2, int _c2, char _promo = 0, bool _cap = false, int _guess = 0)
        : r1(_r1), c1(_c1), r2(_r2), c2(_c2), promo(_promo), isCapture(_cap), scoreGuess(_guess) {}

    bool isValid() const { return r1 >= 0 && r2 >= 0; }
    int fromSq() const { return r1 * 8 + c1; }
    int toSq() const { return r2 * 8 + c2; }

    bool operator==(const Move& o) const {
        return r1 == o.r1 && c1 == o.c1 && r2 == o.r2 && c2 == o.c2 && promo == o.promo;
    }

    string toUCI() const {
        if (r1 < 0) return "0000";
        string s;
        s += char('a' + c1);
        s += char('0' + (8 - r1));
        s += char('a' + c2);
        s += char('0' + (8 - r2));
        if (promo != 0) s += char(tolower(promo));
        return s;
    }
};

uint64_t ZOBRIST_PIECE[12][64];
uint64_t ZOBRIST_SIDE;
uint64_t ZOBRIST_CASTLE[16];

void initZobrist() {
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    auto nextRand = [&]() {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        return seed * 0x2545F4914F6CDD1DULL;
    };
    for (int p = 0; p < 12; p++)
        for (int sq = 0; sq < 64; sq++)
            ZOBRIST_PIECE[p][sq] = nextRand();
    ZOBRIST_SIDE = nextRand();
    for (int c = 0; c < 16; c++)
        ZOBRIST_CASTLE[c] = nextRand();
}

enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };

struct TTEntry {
    uint64_t key = 0;
    double score = 0.0;
    int16_t depth = -1;
    TTFlag flag = TT_NONE;
    Move bestMove;
};

const size_t TT_SIZE = 1 << 19;
vector<TTEntry> TT(TT_SIZE);

Move COUNTERMOVE_TABLE[64][64];
int CONT_HISTORY[12][64][12][64];

void clearHeuristics() {
    for (int i = 0; i < 64; i++)
        for (int j = 0; j < 64; j++)
            COUNTERMOVE_TABLE[i][j] = Move();
    memset(CONT_HISTORY, 0, sizeof(CONT_HISTORY));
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

struct Board {
    char grid[8][8];
    bool whiteTurn;
    bool wCastleK, wCastleQ, bCastleK, bCastleQ;

    void reset() {
        const char* init[8] = {
            "rnbqkbnr", "pppppppp", "........", "........",
            "........", "........", "PPPPPPPP", "RNBQKBNR"
        };
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                grid[r][c] = init[r][c];
        whiteTurn = true;
        wCastleK = wCastleQ = bCastleK = bCastleQ = true;
    }

    uint64_t computeZobrist() const {
        uint64_t h = 0;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                char p = grid[r][c];
                if (p != '.') {
                    int pl = pieceToPlane(p);
                    if (pl >= 0) h ^= ZOBRIST_PIECE[pl][r * 8 + c];
                }
            }
        }
        if (!whiteTurn) h ^= ZOBRIST_SIDE;
        int cMask = (wCastleK ? 1 : 0) | (wCastleQ ? 2 : 0) | (bCastleK ? 4 : 0) | (bCastleQ ? 8 : 0);
        h ^= ZOBRIST_CASTLE[cMask];
        return h;
    }

    void loadFEN(const string& fen) {
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                grid[r][c] = '.';
        wCastleK = wCastleQ = bCastleK = bCastleQ = false;

        istringstream iss(fen);
        string placement, turn, castling;
        iss >> placement >> turn >> castling;

        int r = 0, c = 0;
        for (char ch : placement) {
            if (ch == '/') { r++; c = 0; }
            else if (isdigit(ch)) { c += (ch - '0'); }
            else { if (r < 8 && c < 8) grid[r][c++] = ch; }
        }
        whiteTurn = (turn == "w");
        if (castling.find('K') != string::npos) wCastleK = true;
        if (castling.find('Q') != string::npos) wCastleQ = true;
        if (castling.find('k') != string::npos) bCastleK = true;
        if (castling.find('q') != string::npos) bCastleQ = true;
    }

    static inline bool isWhitePiece(char p) { return p >= 'A' && p <= 'Z'; }
    static inline bool isBlackPiece(char p) { return p >= 'a' && p <= 'z'; }
    static inline bool inBounds(int r, int c) { return r >= 0 && r < 8 && c >= 0 && c < 8; }

    static inline int pieceValue(char p) {
        switch (toupper(p)) {
            case 'P': return 100; case 'N': return 310; case 'B': return 330;
            case 'R': return 500; case 'Q': return 900; case 'K': return 10000;
            default: return 0;
        }
    }

    uint64_t getPinnedMask(bool forWhite) const {
        uint64_t pinnedMask = 0ULL;
        char kChar = forWhite ? 'K' : 'k';
        int kr = -1, kc = -1;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                if (grid[r][c] == kChar) { kr = r; kc = c; break; }
            }
            if (kr != -1) break;
        }
        if (kr == -1) return 0ULL;

        const int dirs[8][2] = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
        for (int d = 0; d < 8; d++) {
            int r = kr + dirs[d][0], c = kc + dirs[d][1];
            int friendlySq = -1;
            while (inBounds(r, c)) {
                char p = grid[r][c];
                if (p != '.') {
                    bool isFriendly = forWhite ? isWhitePiece(p) : isBlackPiece(p);
                    if (isFriendly) {
                        if (friendlySq == -1) friendlySq = r * 8 + c;
                        else break;
                    } else {
                        if (friendlySq != -1) {
                            char up = toupper(p);
                            bool isStraight = (d < 4);
                            if (up == 'Q' || (isStraight && up == 'R') || (!isStraight && up == 'B')) {
                                pinnedMask |= (1ULL << friendlySq);
                            }
                        }
                        break;
                    }
                }
                r += dirs[d][0]; c += dirs[d][1];
            }
        }
        return pinnedMask;
    }

    int getSmallestAttackerOnBoard(const char tempGrid[8][8], int tr, int tc, bool byWhite, int& attR, int& attC) const {
        int pDir = byWhite ? 1 : -1;
        char pawn = byWhite ? 'P' : 'p';
        if (inBounds(tr + pDir, tc - 1) && tempGrid[tr + pDir][tc - 1] == pawn) { attR = tr + pDir; attC = tc - 1; return 100; }
        if (inBounds(tr + pDir, tc + 1) && tempGrid[tr + pDir][tc + 1] == pawn) { attR = tr + pDir; attC = tc + 1; return 100; }

        const int nr[8] = {-2,-2,-1,-1,1,1,2,2}, nc[8] = {-1,1,-2,2,-2,2,-1,1};
        char knight = byWhite ? 'N' : 'n';
        for (int i = 0; i < 8; i++) {
            int r = tr + nr[i], c = tc + nc[i];
            if (inBounds(r, c) && tempGrid[r][c] == knight) { attR = r; attC = c; return 310; }
        }

        const int dr[4] = {-1, -1, 1, 1}, dc[4] = {-1, 1, -1, 1};
        char bishop = byWhite ? 'B' : 'b', queen = byWhite ? 'Q' : 'q';
        int qR = -1, qC = -1;
        for (int d = 0; d < 4; d++) {
            int r = tr + dr[d], c = tc + dc[d];
            while (inBounds(r, c)) {
                char p = tempGrid[r][c];
                if (p != '.') {
                    if (p == bishop) { attR = r; attC = c; return 330; }
                    if (p == queen && qR == -1) { qR = r; qC = c; }
                    break;
                }
                r += dr[d]; c += dc[d];
            }
        }

        const int sr[4] = {-1, 1, 0, 0}, sc[4] = {0, 0, -1, 1};
        char rook = byWhite ? 'R' : 'r';
        for (int d = 0; d < 4; d++) {
            int r = tr + sr[d], c = tc + sc[d];
            while (inBounds(r, c)) {
                char p = tempGrid[r][c];
                if (p != '.') {
                    if (p == rook) { attR = r; attC = c; return 500; }
                    if (p == queen && qR == -1) { qR = r; qC = c; }
                    break;
                }
                r += sr[d]; c += sc[d];
            }
        }

        if (qR != -1) { attR = qR; attC = qC; return 900; }

        char king = byWhite ? 'K' : 'k';
        for (int rOff = -1; rOff <= 1; rOff++) {
            for (int cOff = -1; cOff <= 1; cOff++) {
                if ((rOff != 0 || cOff != 0) && inBounds(tr + rOff, tc + cOff) && tempGrid[tr + rOff][tc + cOff] == king) {
                    attR = tr + rOff; attC = tc + cOff; return 10000;
                }
            }
        }
        return 0;
    }

    int getSmallestAttackerValue(int tr, int tc, bool byWhite) const {
        int r, c;
        return getSmallestAttackerOnBoard(grid, tr, tc, byWhite, r, c);
    }

    int staticExchangeEval(const Move& m) const {
        char attacker = grid[m.r1][m.c1];
        char target = grid[m.r2][m.c2];
        int gain[32];
        int depth = 0;

        char tempGrid[8][8];
        memcpy(tempGrid, grid, sizeof(grid));

        gain[0] = (target != '.') ? pieceValue(target) : 0;
        if (m.promo != 0) gain[0] += pieceValue(m.promo) - 100;

        int curPieceVal = (m.promo != 0) ? pieceValue(m.promo) : pieceValue(attacker);
        tempGrid[m.r2][m.c2] = (m.promo != 0) ? m.promo : attacker;
        tempGrid[m.r1][m.c1] = '.';

        bool sideToMove = !whiteTurn;
        while (depth < 30) {
            int attR = -1, attC = -1;
            int nextAttVal = getSmallestAttackerOnBoard(tempGrid, m.r2, m.c2, sideToMove, attR, attC);
            if (nextAttVal == 0) break;

            depth++;
            gain[depth] = curPieceVal - gain[depth - 1];
            if (max(-gain[depth - 1], gain[depth]) < 0) break;

            curPieceVal = nextAttVal;
            tempGrid[m.r2][m.c2] = tempGrid[attR][attC];
            tempGrid[attR][attC] = '.';
            sideToMove = !sideToMove;
        }

        while (--depth > 0) {
            gain[depth - 1] = -max(-gain[depth - 1], gain[depth]);
        }
        return gain[0];
    }

    bool isSquareAttacked(int tr, int tc, bool byWhite) const {
        return getSmallestAttackerValue(tr, tc, byWhite) > 0;
    }

    bool isInCheck(bool whiteKing) const {
        char k = whiteKing ? 'K' : 'k';
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                if (grid[r][c] == k) return isSquareAttacked(r, c, !whiteKing);
        return true;
    }

    void makeMove(const Move& m) {
        char p = grid[m.r1][m.c1];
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

        if (toupper(p) == 'P' && m.c1 != m.c2 && grid[m.r2][m.c2] == '.') {
            grid[m.r1][m.c2] = '.';
        }

        grid[m.r2][m.c2] = (m.promo != 0) ? m.promo : p;
        grid[m.r1][m.c1] = '.';
        whiteTurn = !whiteTurn;
    }

    void applyUCIMove(const string& uci) {
        if (uci.size() < 4) return;
        int c1 = uci[0] - 'a';
        int r1 = 8 - (uci[1] - '0');
        int c2 = uci[2] - 'a';
        int r2 = 8 - (uci[3] - '0');
        char promo = 0;
        if (uci.size() >= 5) {
            promo = whiteTurn ? toupper(uci[4]) : tolower(uci[4]);
        }
        makeMove({r1, c1, r2, c2, promo, false, 0});
    }

    vector<Move> generateLegalMoves(bool capturesOnly = false, const Move& ttMove = Move(), const Move& prevMove = Move(), int prevPiece = -1) const {
        vector<Move> pseudo;
        pseudo.reserve(36);
        uint64_t pinned = getPinnedMask(whiteTurn);
        Move counterMove = prevMove.isValid() ? COUNTERMOVE_TABLE[prevMove.fromSq()][prevMove.toSq()] : Move();

        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                char p = grid[r][c];
                if (p == '.') continue;
                if (whiteTurn && !isWhitePiece(p)) continue;
                if (!whiteTurn && !isBlackPiece(p)) continue;

                int sq = r * 8 + c;
                bool isPinned = (pinned & (1ULL << sq)) != 0;
                int pPlane = pieceToPlane(p);
                char up = toupper(p);

                auto addMove = [&](int r2, int c2, char promo = 0) {
                    char target = grid[r2][c2];
                    bool cap = (target != '.');
                    if (cap) {
                        if (whiteTurn && isWhitePiece(target)) return;
                        if (!whiteTurn && isBlackPiece(target)) return;
                    }
                    if (capturesOnly && !cap && promo == 0) return;

                    Move m(r, c, r2, c2, promo, cap || promo != 0, 0);
                    if (ttMove.isValid() && m == ttMove) {
                        m.scoreGuess = 1000000;
                    } else if (cap || promo != 0) {
                        int seeVal = staticExchangeEval(m);
                        if (seeVal >= 0) {
                            int pawnBonus = (toupper(target) == 'P') ? 25000 : 0;
                            m.scoreGuess = 100000 + seeVal * 10 + pawnBonus;
                        } else {
                            m.scoreGuess = -50000 + seeVal;
                        }
                    } else {
                        int hist = 0;
                        if (counterMove.isValid() && m == counterMove) hist += 15000;
                        if (prevPiece >= 0 && prevMove.isValid() && pPlane >= 0) {
                            hist += CONT_HISTORY[prevPiece][prevMove.toSq()][pPlane][m.toSq()];
                        }
                        if (isPinned) hist -= 500;
                        m.scoreGuess = hist;
                    }
                    pseudo.push_back(m);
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
                    const int nr[8] = {-2,-2,-1,-1,1,1,2,2}, nc[8] = {-1,1,-2,2,-2,2,-1,1};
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
                                pseudo.push_back(Move(7, 4, 7, 6, 0, false, 8000));
                            if (wCastleQ && grid[7][3] == '.' && grid[7][2] == '.' && grid[7][1] == '.' && grid[7][0] == 'R' &&
                                !isSquareAttacked(7, 3, false) && !isSquareAttacked(7, 2, false))
                                pseudo.push_back(Move(7, 4, 7, 2, 0, false, 7000));
                        } else if (!whiteTurn && r == 0 && c == 4 && !isInCheck(false)) {
                            if (bCastleK && grid[0][5] == '.' && grid[0][6] == '.' && grid[0][7] == 'r' &&
                                !isSquareAttacked(0, 5, true) && !isSquareAttacked(0, 6, true))
                                pseudo.push_back(Move(0, 4, 0, 6, 0, false, 8000));
                            if (bCastleQ && grid[0][3] == '.' && grid[0][2] == '.' && grid[0][1] == '.' && grid[0][0] == 'r' &&
                                !isSquareAttacked(0, 3, true) && !isSquareAttacked(0, 2, true))
                                pseudo.push_back(Move(0, 4, 0, 2, 0, false, 7000));
                        }
                    }
                } else {
                    const int dirs[8][2] = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
                    int startD = (up == 'B') ? 4 : 0, endD = (up == 'R') ? 4 : 8;
                    for (int d = startD; d < endD; d++) {
                        int r2 = r + dirs[d][0], c2 = c + dirs[d][1];
                        while (inBounds(r2, c2)) {
                            char t = grid[r2][c2];
                            if (t == '.') { if (!capturesOnly) addMove(r2, c2); }
                            else {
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
        sort(legal.begin(), legal.end(), [](const Move& a, const Move& b) { return a.scoreGuess > b.scoreGuess; });
        return legal;
    }
};

inline double fastTanh(double x) {
    if (x < -3.0) return -1.0;
    if (x > 3.0) return 1.0;
    double x2 = x * x;
    return x * (27.0 + x2) / (27.0 + 9.0 * x2);
}

int extractBoardFeatures(const Board& b, int* feats, double& strategicScoreOut) {
    int featCount = 0;
    double wMat = 0.0, bMat = 0.0, pos = 0.0;
    int wKr = 7, wKc = 4, bKr = 0, bKc = 4;
    int wUndevelopedMinors = 0, bUndevelopedMinors = 0;
    bool wQueenOut = false, bQueenOut = false;
    int wActiveRooks = 0, bActiveRooks = 0;
    double threatScore = 0.0;

    uint64_t wPinned = b.getPinnedMask(true);
    uint64_t bPinned = b.getPinnedMask(false);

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
                if (isW) { wKr = r; wKc = c; } else { bKr = r; bKc = c; }
            } else {
                int pValInt = Board::pieceValue(p);
                double val = pValInt / 100.0;
                if (isW) wMat += val; else bMat += val;

                if (isW && (wPinned & (1ULL << sq))) threatScore -= val * 0.25;
                if (!isW && (bPinned & (1ULL << sq))) threatScore += val * 0.25;

                int attackerVal = b.getSmallestAttackerValue(r, c, !isW);
                if (attackerVal > 0) {
                    int defenderVal = b.getSmallestAttackerValue(r, c, isW);
                    if (defenderVal == 0) {
                        double penalty = val * 0.55;
                        threatScore += isW ? -penalty : penalty;
                    } else if (attackerVal < pValInt) {
                        double penalty = (val - (attackerVal / 100.0)) * 0.45;
                        threatScore += isW ? -penalty : penalty;
                    }
                }
            }

            if (p == 'P' && r <= 3) pos += (4 - r) * 0.25;
            else if (p == 'p' && r >= 4) pos -= (r - 3) * 0.25;

            if (isW) {
                if (r == 7 && (p == 'N' || p == 'B')) wUndevelopedMinors++;
                if (p == 'Q' && r < 6) wQueenOut = true;
                if (p == 'R' && r < 6) wActiveRooks++;
                if ((p == 'q' || p == 'r') && r >= 6) threatScore -= 0.85;
            } else {
                if (r == 0 && (p == 'n' || p == 'b')) bUndevelopedMinors++;
                if (p == 'q' && r > 1) bQueenOut = true;
                if (p == 'r' && r > 1) bActiveRooks++;
                if ((p == 'Q' || p == 'R') && r <= 1) threatScore += 0.85;
            }

            int pBonus = 0;
            if (up == 'P') pBonus = PST_PAWN[pstIdx];
            else if (up == 'N') pBonus = PST_KNIGHT[pstIdx];
            else if (up == 'B') pBonus = PST_BISHOP[pstIdx];
            else if (up == 'R') pBonus = PST_ROOK[pstIdx];
            else if (up == 'Q') pBonus = PST_QUEEN[pstIdx];
            else if (up == 'K') pBonus = ((wMat + bMat) <= 18.0) ? 0 : PST_KING[pstIdx];
            pos += isW ? (pBonus / 100.0) : -(pBonus / 100.0);
        }
    }

    if ((wMat + bMat) > 14.0) {
        int wKingThreats = 0, bKingThreats = 0;
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                if (dr == 0 && dc == 0) continue;
                if (Board::inBounds(wKr + dr, wKc + dc) && b.isSquareAttacked(wKr + dr, wKc + dc, false)) wKingThreats++;
                if (Board::inBounds(bKr + dr, bKc + dc) && b.isSquareAttacked(bKr + dr, bKc + dc, true)) bKingThreats++;
            }
        }
        threatScore -= (wKingThreats * 0.30);
        threatScore += (bKingThreats * 0.30);

        if (wKr == 7) {
            for (int dc = -1; dc <= 1; dc++) {
                if (Board::inBounds(6, wKc + dc) && b.grid[6][wKc + dc] == 'P') pos += 0.20;
            }
        }
        if (bKr == 0) {
            for (int dc = -1; dc <= 1; dc++) {
                if (Board::inBounds(1, bKc + dc) && b.grid[1][bKc + dc] == 'p') pos -= 0.20;
            }
        }
    }

    if (wQueenOut && wUndevelopedMinors >= 2) pos -= 0.45 * wUndevelopedMinors;
    if (bQueenOut && bUndevelopedMinors >= 2) pos += 0.45 * bUndevelopedMinors;

    double matDiff = wMat - bMat;
    double mopUpBonus = 0.0;

    if (matDiff >= 3.0 && bMat <= 8.0) {
        double bCenterDist = abs(bKr - 3.5) + abs(bKc - 3.5);
        double kingDist = abs(wKr - bKr) + abs(wKc - bKc);
        mopUpBonus += (bCenterDist * 0.55) + ((14.0 - kingDist) * 0.30) + (wActiveRooks * 0.85);
        if (b.isInCheck(false)) mopUpBonus += 0.50;
    } else if (matDiff <= -3.0 && wMat <= 8.0) {
        double wCenterDist = abs(wKr - 3.5) + abs(wKc - 3.5);
        double kingDist = abs(wKr - bKr) + abs(wKc - bKc);
        mopUpBonus -= (wCenterDist * 0.55) + ((14.0 - kingDist) * 0.30) + (bActiveRooks * 0.85);
        if (b.isInCheck(true)) mopUpBonus -= 0.50;
    }

    strategicScoreOut = matDiff + (pos * 0.35) + mopUpBonus + threatScore;
    return featCount;
}

double evaluateNegamax(const Board& b, const Brain& brain) {
    int feats[32];
    double strategicScore = 0.0;
    int featCount = extractBoardFeatures(b, feats, strategicScore);

    double out = brain.outputBias;
    for (int j = 0; j < HIDDEN_SIZE; j++) {
        double sum = brain.hiddenBias[j];
        for (int k = 0; k < featCount; k++) sum += brain.weightsIH[feats[k] * HIDDEN_SIZE + j];
        out += fastTanh(sum) * brain.weightsHO[j];
    }
    double whiteScore = (out * 0.45) + (strategicScore * 0.65);
    return b.whiteTurn ? whiteScore : -whiteScore;
}

struct SearchControl {
    chrono::steady_clock::time_point startTime;
    int maxMillis;
    bool timeUp;
    bool isPondering;
    uint64_t nodes;

    bool checkTime() {
        if (isPondering) return false;
        if ((nodes & 1023) == 0) {
            auto elapsed = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - startTime).count();
            if (elapsed >= maxMillis) timeUp = true;
        }
        return timeUp;
    }
};

double quiescenceNegamax(const Board& b, double alpha, double beta, const Brain& brain, SearchControl& sc, int qDepth = 0) {
    sc.nodes++;
    if (sc.checkTime()) return 0.0;

    bool inCheck = b.isInCheck(b.whiteTurn);
    double standPat = evaluateNegamax(b, brain);

    if (!inCheck) {
        if (qDepth >= 3) return standPat;
        if (standPat >= beta) return beta;
        if (standPat > alpha) alpha = standPat;
    } else if (qDepth >= 4) {
        return standPat;
    }

    vector<Move> moves = b.generateLegalMoves(!inCheck);
    if (inCheck && moves.empty()) {
        return -MATE_SCORE + qDepth;
    }

    for (const auto& m : moves) {
        if (!inCheck && m.isCapture && m.promo == 0) {
            if (b.staticExchangeEval(m) < -50) continue;
        }

        Board next = b;
        next.makeMove(m);
        double score = -quiescenceNegamax(next, -beta, -alpha, brain, sc, qDepth + 1);
        if (sc.timeUp) return alpha;
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

bool isRepeatedPosition(uint64_t key, const vector<uint64_t>& history) {
    int count = 0;
    for (uint64_t h : history) {
        if (h == key) count++;
    }
    return count >= 1;
}

double pvsSearch(const Board& b, int depth, int ply, double alpha, double beta, const Brain& brain,
                 vector<uint64_t>& pathHistory, SearchControl& sc, Move prevMove, int prevPiece, Move excludedMove = Move()) {
    sc.nodes++;
    if (sc.checkTime()) return 0.0;

    uint64_t zKey = b.computeZobrist();
    if (ply > 0 && isRepeatedPosition(zKey, pathHistory)) {
        return 0.0;
    }

    bool inCheck = b.isInCheck(b.whiteTurn);
    if (inCheck) depth++;

    if (depth <= 0) {
        return quiescenceNegamax(b, alpha, beta, brain, sc, 0);
    }

    bool isPV = (beta - alpha) > 1e-4;
    double origAlpha = alpha;

    TTEntry& ttEntry = TT[zKey & (TT_SIZE - 1)];
    Move ttMove;
    bool ttHit = (ttEntry.key == zKey && ttEntry.flag != TT_NONE && !excludedMove.isValid());
    if (ttHit) {
        ttMove = ttEntry.bestMove;
        if (!isPV && ttEntry.depth >= depth) {
            if (ttEntry.flag == TT_EXACT) return ttEntry.score;
            if (ttEntry.flag == TT_ALPHA && ttEntry.score <= alpha) return ttEntry.score;
            if (ttEntry.flag == TT_BETA && ttEntry.score >= beta) return ttEntry.score;
        }
    }

    vector<Move> moves = b.generateLegalMoves(false, ttMove, prevMove, prevPiece);
    if (moves.empty()) {
        if (inCheck) return -MATE_SCORE + ply;
        return 0.0;
    }

    int singularExt = 0;
    if (ply > 0 && depth >= 4 && ttHit && ttMove.isValid() && !excludedMove.isValid() &&
        ttEntry.depth >= depth - 2 && (ttEntry.flag == TT_BETA || ttEntry.flag == TT_EXACT) &&
        abs(ttEntry.score) < MATE_SCORE - 100) {
        double singularBeta = ttEntry.score - 1.25;
        int reducedDepth = (depth - 1) / 2;
        double sVal = pvsSearch(b, reducedDepth, ply, singularBeta - 1e-4, singularBeta, brain,
                                pathHistory, sc, prevMove, prevPiece, ttMove);
        if (!sc.timeUp && sVal < singularBeta) {
            singularExt = 1;
        }
    }

    pathHistory.push_back(zKey);
    Move bestMove = moves[0];
    double bestScore = -INF_SCORE;
    int movesSearched = 0;

    for (const auto& m : moves) {
        if (excludedMove.isValid() && m == excludedMove) continue;

        int movingPlane = pieceToPlane(b.grid[m.r1][m.c1]);
        Board next = b;
        next.makeMove(m);
        bool givesCheck = next.isInCheck(next.whiteTurn);

        int extension = (m == ttMove) ? singularExt : 0;
        int newDepth = depth - 1 + extension;
        double score = 0.0;

        if (movesSearched == 0) {
            score = -pvsSearch(next, newDepth, ply + 1, -beta, -alpha, brain, pathHistory, sc, m, movingPlane);
        } else {
            int reduction = 0;
            if (depth >= 3 && movesSearched >= 3 && !m.isCapture && m.promo == 0 && !inCheck && !givesCheck) {
                reduction = 1;
                if (movesSearched >= 7 && depth >= 4) reduction = 2;
                if (isPV) reduction = max(0, reduction - 1);
            }

            score = -pvsSearch(next, max(0, newDepth - reduction), ply + 1, -alpha - 1e-4, -alpha,
                               brain, pathHistory, sc, m, movingPlane);

            if (!sc.timeUp && reduction > 0 && score > alpha) {
                score = -pvsSearch(next, newDepth, ply + 1, -alpha - 1e-4, -alpha,
                                   brain, pathHistory, sc, m, movingPlane);
            }

            if (!sc.timeUp && score > alpha && score < beta) {
                score = -pvsSearch(next, newDepth, ply + 1, -beta, -alpha,
                                   brain, pathHistory, sc, m, movingPlane);
            }
        }

        if (sc.timeUp) {
            pathHistory.pop_back();
            return bestScore > -INF_SCORE ? bestScore : alpha;
        }

        movesSearched++;
        if (score > bestScore) {
            bestScore = score;
            bestMove = m;
        }
        if (score > alpha) {
            alpha = score;
        }
        if (alpha >= beta) {
            if (!m.isCapture && m.promo == 0) {
                if (prevMove.isValid()) {
                    COUNTERMOVE_TABLE[prevMove.fromSq()][prevMove.toSq()] = m;
                    if (prevPiece >= 0 && movingPlane >= 0) {
                        int bonus = depth * depth * 12;
                        int& histVal = CONT_HISTORY[prevPiece][prevMove.toSq()][movingPlane][m.toSq()];
                        histVal = min(12000, histVal + bonus);
                    }
                }
            }
            break;
        }
    }

    pathHistory.pop_back();

    if (!excludedMove.isValid() && !sc.timeUp) {
        ttEntry.key = zKey;
        ttEntry.score = bestScore;
        ttEntry.depth = (int16_t)depth;
        ttEntry.bestMove = bestMove;
        if (bestScore <= origAlpha) ttEntry.flag = TT_ALPHA;
        else if (bestScore >= beta) ttEntry.flag = TT_BETA;
        else ttEntry.flag = TT_EXACT;
    }

    return bestScore;
}

double computeTacticalRuleBonus(const Board& b, const Move& m) {
    double bonus = 0.0;
    char target = b.grid[m.r2][m.c2];
    int seeVal = m.isCapture ? b.staticExchangeEval(m) : 0;

    if (m.isCapture && toupper(target) == 'P' && seeVal >= 0) {
        bonus += 0.65;
        if ((b.whiteTurn && m.r2 >= 4) || (!b.whiteTurn && m.r2 <= 3)) {
            bonus += 0.45;
        }
    }

    if (m.isCapture && seeVal < -100) {
        bonus -= 3.5;
    }

    Board next = b;
    next.makeMove(m);
    bool weAreWhite = b.whiteTurn;

    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            char p = next.grid[r][c];
            if (p == '.') continue;
            bool isOurs = weAreWhite ? Board::isWhitePiece(p) : Board::isBlackPiece(p);
            if (!isOurs || toupper(p) == 'K' || toupper(p) == 'P') continue;

            int myVal = Board::pieceValue(p);
            int attVal = next.getSmallestAttackerValue(r, c, !weAreWhite);
            if (attVal > 0) {
                int defVal = next.getSmallestAttackerValue(r, c, weAreWhite);
                if (defVal == 0) {
                    bonus -= (myVal / 100.0) * 0.70;
                } else if (attVal < myVal) {
                    bonus -= ((myVal - attVal) / 100.0) * 0.55;
                }
            }
        }
    }

    return bonus;
}

Move getPonderMoveFromTT(const Board& b, const Move& bestMove) {
    if (!bestMove.isValid()) return Move();
    Board next = b;
    next.makeMove(bestMove);
    uint64_t nextKey = next.computeZobrist();
    TTEntry& entry = TT[nextKey & (TT_SIZE - 1)];
    if (entry.key == nextKey && entry.bestMove.isValid()) {
        return entry.bestMove;
    }
    return Move();
}

struct SearchResult {
    Move bestMove;
    Move ponderMove;
};

SearchResult findBestMoveProMultiPV(const Board& b, Brain& brain, const vector<uint64_t>& gameHistory,
                                    int timeBudgetMs, int maxDepthLimit, int multiPVCount, bool isPonderMode) {
    vector<Move> rootMoves = b.generateLegalMoves(false);
    if (rootMoves.empty()) return {Move(), Move()};
    if (rootMoves.size() == 1) return {rootMoves[0], Move()};

    SearchControl sc;
    sc.startTime = chrono::steady_clock::now();
    sc.maxMillis = timeBudgetMs;
    sc.timeUp = false;
    sc.isPondering = isPonderMode;
    sc.nodes = 0;

    int activeMultiPV = max(1, min((int)rootMoves.size(), multiPVCount));
    Move globalBestMove = rootMoves[0];
    double globalBestScore = 0.0;

    for (int currentDepth = 2; currentDepth <= maxDepthLimit; currentDepth++) {
        vector<pair<double, Move>> scoredMoves;
        vector<uint64_t> pathHistory = gameHistory;

        auto it = find(rootMoves.begin(), rootMoves.end(), globalBestMove);
        if (it != rootMoves.end() && it != rootMoves.begin()) {
            rotate(rootMoves.begin(), it, it + 1);
        }

        for (size_t i = 0; i < rootMoves.size(); i++) {
            const Move& m = rootMoves[i];
            int movingPlane = pieceToPlane(b.grid[m.r1][m.c1]);
            Board next = b;
            next.makeMove(m);

            double alpha = -INF_SCORE;
            double beta = INF_SCORE;
            double score = -pvsSearch(next, currentDepth - 1, 1, -beta, -alpha, brain, pathHistory, sc, m, movingPlane);

            if (sc.timeUp) break;

            if (abs(score) < MATE_SCORE - 100) {
                score += computeTacticalRuleBonus(b, m);
            }
            scoredMoves.push_back({score, m});
        }

        if (sc.timeUp) break;

        sort(scoredMoves.begin(), scoredMoves.end(), [](const pair<double, Move>& a, const pair<double, Move>& b) {
            return a.first > b.first;
        });

        for (size_t i = 0; i < scoredMoves.size(); i++) {
            rootMoves[i] = scoredMoves[i].second;
        }

        globalBestMove = scoredMoves[0].second;
        globalBestScore = scoredMoves[0].first;

        long long elapsedMs = max(1LL, (long long)chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - sc.startTime).count());
        for (int pvIdx = 0; pvIdx < activeMultiPV && pvIdx < (int)scoredMoves.size(); pvIdx++) {
            double scVal = scoredMoves[pvIdx].first;
            int cp = (int)round(scVal * 100.0);
            Move pvMove = scoredMoves[pvIdx].second;
            Move pvReply = getPonderMoveFromTT(b, pvMove);

            cout << "info depth " << currentDepth
                 << " multipv " << (pvIdx + 1)
                 << " score cp " << cp
                 << " nodes " << sc.nodes
                 << " time " << elapsedMs
                 << " pv " << pvMove.toUCI();
            if (pvReply.isValid()) cout << " " << pvReply.toUCI();
            cout << "\n" << flush;
        }

        if (abs(globalBestScore) > MATE_SCORE - 100) {
            break;
        }
    }

    if (abs(globalBestScore) < 50.0 && globalBestScore != 0.0) {
        Board next = b;
        next.makeMove(globalBestMove);
        int feats[32];
        double dummy = 0.0;
        int fCnt = extractBoardFeatures(next, feats, dummy);
        double whiteTarget = b.whiteTurn ? globalBestScore : -globalBestScore;
        brain.trainFromSearch(feats, fCnt, whiteTarget, 0.0015);
    }

    Move ponderMove = OPTION_PONDER ? getPonderMoveFromTT(b, globalBestMove) : Move();
    return {globalBestMove, ponderMove};
}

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
    return (res == CURLE_OK && httpCode == 200);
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
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return (res == CURLE_OK && (httpCode == 200 || httpCode == 201));
}

int main() {
    initZobrist();
    clearHeuristics();
    curl_global_init(CURL_GLOBAL_ALL);

    Brain brain;
    const string localBin = "chess_ai_weights.bin";
    if (downloadWeightsFromSupabase(localBin)) {
        brain.loadFromFile(localBin);
    }

    Board board;
    board.reset();
    vector<uint64_t> gameHistory;
    gameHistory.push_back(board.computeZobrist());

    string line;
    int movesSinceSync = 0;

    while (getline(cin, line)) {
        istringstream iss(line);
        string cmd;
        iss >> cmd;

        if (cmd == "uci") {
            cout << "id name PersonalSwarmAI_Pro_Gen" << brain.gen << "\n";
            cout << "id author CustomSwarm\n";
            cout << "option name MultiPV type spin default 1 min 1 max 5\n";
            cout << "option name Ponder type check default false\n";
            cout << "uciok\n" << flush;
        } else if (cmd == "setoption") {
            string tok, name, val;
            while (iss >> tok) {
                if (tok == "name") iss >> name;
                else if (tok == "value") iss >> val;
            }
            if (name == "MultiPV") OPTION_MULTIPV = max(1, min(5, stoi(val)));
            else if (name == "Ponder") OPTION_PONDER = (val == "true" || val == "1");
        } else if (cmd == "isready") {
            cout << "readyok\n" << flush;
        } else if (cmd == "ucinewgame") {
            if (movesSinceSync > 0) {
                brain.totalGames++;
                brain.saveToFile(localBin);
                uploadWeightsToSupabase(localBin);
                movesSinceSync = 0;
            }
            if (downloadWeightsFromSupabase(localBin)) {
                brain.loadFromFile(localBin);
            }
            clearHeuristics();
            fill(TT.begin(), TT.end(), TTEntry());
            board.reset();
            gameHistory.clear();
            gameHistory.push_back(board.computeZobrist());
        } else if (cmd == "position") {
            string sub;
            iss >> sub;
            gameHistory.clear();
            if (sub == "startpos") {
                board.reset();
                gameHistory.push_back(board.computeZobrist());
            } else if (sub == "fen") {
                string fenStr, token;
                while (iss >> token && token != "moves") {
                    if (!fenStr.empty()) fenStr += " ";
                    fenStr += token;
                }
                board.loadFEN(fenStr);
                gameHistory.push_back(board.computeZobrist());
                if (token == "moves") {
                    string mv;
                    while (iss >> mv) {
                        board.applyUCIMove(mv);
                        gameHistory.push_back(board.computeZobrist());
                    }
                    continue;
                }
            }
            string token;
            while (iss >> token) {
                if (token == "moves") {
                    string mv;
                    while (iss >> mv) {
                        board.applyUCIMove(mv);
                        gameHistory.push_back(board.computeZobrist());
                    }
                }
            }
        } else if (cmd == "go") {
            int wtime = 60000, btime = 60000, winc = 0, binc = 0, movetime = -1;
            bool isPonder = false;
            string tok;
            while (iss >> tok) {
                if (tok == "wtime") iss >> wtime;
                else if (tok == "btime") iss >> btime;
                else if (tok == "winc") iss >> winc;
                else if (tok == "binc") iss >> binc;
                else if (tok == "movetime") iss >> movetime;
                else if (tok == "ponder") isPonder = true;
            }

            int timeBudgetMs = 1000;
            int maxDepthLimit = 7;
            int runMultiPV = OPTION_MULTIPV;

            if (movetime > 0) {
                timeBudgetMs = max(150, movetime - 50);
                maxDepthLimit = (timeBudgetMs >= 1500) ? 8 : 6;
            } else {
                int myTime = board.whiteTurn ? wtime : btime;
                int myInc = board.whiteTurn ? winc : binc;

                if (myTime < 15000) {
                    timeBudgetMs = 200;
                    maxDepthLimit = 5;
                    runMultiPV = min(1, OPTION_MULTIPV);
                } else if (myTime < 130000) {
                    timeBudgetMs = max(350, (myTime / 35) + (int)(myInc * 0.65));
                    maxDepthLimit = 7;
                    runMultiPV = min(2, OPTION_MULTIPV);
                } else if (myTime < 250000) {
                    timeBudgetMs = min(4500, max(900, (myTime / 30) + (int)(myInc * 0.70)));
                    maxDepthLimit = 8;
                    runMultiPV = OPTION_MULTIPV;
                } else {
                    timeBudgetMs = min(6000, max(1800, (myTime / 28) + (int)(myInc * 0.75)));
                    maxDepthLimit = 9;
                    runMultiPV = OPTION_MULTIPV;
                }
            }

            SearchResult res = findBestMoveProMultiPV(board, brain, gameHistory, timeBudgetMs, maxDepthLimit, runMultiPV, isPonder);
            movesSinceSync++;
            if (movesSinceSync >= 15) {
                brain.saveToFile(localBin);
                uploadWeightsToSupabase(localBin);
                movesSinceSync = 0;
            }

            cout << "bestmove " << res.bestMove.toUCI();
            if (OPTION_PONDER && res.ponderMove.isValid()) {
                cout << " ponder " << res.ponderMove.toUCI();
            }
            cout << "\n" << flush;
        } else if (cmd == "quit") {
            if (movesSinceSync > 0) {
                brain.saveToFile(localBin);
                uploadWeightsToSupabase(localBin);
            }
            break;
        }
    }

    curl_global_cleanup();
    return 0;
}
