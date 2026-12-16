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
#include <curl/curl.h>

using namespace std;

const string SUPABASE_URL = "https://gpitzmqazekwouyoaldf.supabase.co";
const string SUPABASE_KEY = "sb_publishable_l079aqke2WAMAPQHbp7Oxw_dApVVFGe";
const string BIN_DOWNLOAD_URL = SUPABASE_URL + "/storage/v1/object/public/ai-models/chess_ai_weights.bin";
const string BIN_UPLOAD_URL = SUPABASE_URL + "/storage/v1/object/public/ai-models/chess_ai_weights.bin";

const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 128;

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

    string getPositionKey() const {
        string key;
        key.reserve(66);
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                key += grid[r][c];
        key += (whiteTurn ? 'w' : 'b');
        return key;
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

    bool isSquareAttacked(int tr, int tc, bool byWhite) const {
        int pDir = byWhite ? 1 : -1;
        char pawn = byWhite ? 'P' : 'p';
        if (inBounds(tr + pDir, tc - 1) && grid[tr + pDir][tc - 1] == pawn) return true;
        if (inBounds(tr + pDir, tc + 1) && grid[tr + pDir][tc + 1] == pawn) return true;

        const int nr[8] = {-2,-2,-1,-1,1,1,2,2}, nc[8] = {-1,1,-2,2,-2,2,-1,1};
        char knight = byWhite ? 'N' : 'n';
        for (int i = 0; i < 8; i++)
            if (inBounds(tr + nr[i], tc + nc[i]) && grid[tr + nr[i]][tc + nc[i]] == knight) return true;

        char king = byWhite ? 'K' : 'k';
        for (int dr = -1; dr <= 1; dr++)
            for (int dc = -1; dc <= 1; dc++)
                if ((dr != 0 || dc != 0) && inBounds(tr + dr, tc + dc) && grid[tr + dr][tc + dc] == king) return true;

        const int sr[4] = {-1, 1, 0, 0}, sc[4] = {0, 0, -1, 1};
        char rook = byWhite ? 'R' : 'r', queen = byWhite ? 'Q' : 'q';
        for (int d = 0; d < 4; d++) {
            int r = tr + sr[d], c = tc + sc[d];
            while (inBounds(r, c)) {
                char p = grid[r][c];
                if (p != '.') { if (p == rook || p == queen) return true; break; }
                r += sr[d]; c += sc[d];
            }
        }
        const int dr[4] = {-1, -1, 1, 1}, dc[4] = {-1, 1, -1, 1};
        char bishop = byWhite ? 'B' : 'b';
        for (int d = 0; d < 4; d++) {
            int r = tr + dr[d], c = tc + dc[d];
            while (inBounds(r, c)) {
                char p = grid[r][c];
                if (p != '.') { if (p == bishop || p == queen) return true; break; }
                r += dr[d]; c += dc[d];
            }
        }
        return false;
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
    double wMat = 0.0, bMat = 0.0, pos = 0.0;
    int wKr = 7, wKc = 4, bKr = 0, bKc = 4;
    int wUndevelopedMinors = 0, bUndevelopedMinors = 0;
    bool wQueenOut = false, bQueenOut = false;
    int wActiveRooks = 0, bActiveRooks = 0;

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
                double val = Board::pieceValue(p) / 100.0;
                if (isW) wMat += val; else bMat += val;
            }

            if (isW) {
                if (r == 7 && (p == 'N' || p == 'B')) wUndevelopedMinors++;
                if (p == 'Q' && r < 6) wQueenOut = true;
                if (p == 'R' && r < 6) wActiveRooks++;
            } else {
                if (r == 0 && (p == 'n' || p == 'b')) bUndevelopedMinors++;
                if (p == 'q' && r > 1) bQueenOut = true;
                if (p == 'r' && r > 1) bActiveRooks++;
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
        for (int k = 0; k < featCount; k++) sum += brain.weightsIH[feats[k] * HIDDEN_SIZE + j];
        out += fastTanh(sum) * brain.weightsHO[j];
    }
    return (out * 0.45) + (strategicScore * 0.60);
}

struct SearchControl {
    chrono::steady_clock::time_point startTime;
    int maxMillis;
    bool timeUp;
    uint64_t nodes;

    bool checkTime() {
        if ((nodes & 1023) == 0) {
            auto elapsed = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - startTime).count();
            if (elapsed >= maxMillis) {
                timeUp = true;
            }
        }
        return timeUp;
    }
};

double quiescenceSearch(const Board& b, double alpha, double beta, bool maximizingWhite, const Brain& brain, SearchControl& sc, int qDepth = 0) {
    sc.nodes++;
    if (sc.checkTime()) return 0.0;

    double standPat = evaluatePosition(b, brain);
    if (qDepth >= 2) return standPat;
    if (maximizingWhite) {
        if (standPat >= beta) return beta;
        if (standPat > alpha) alpha = standPat;
        for (const auto& m : b.generateLegalMoves(true)) {
            Board next = b; next.makeMove(m);
            double score = quiescenceSearch(next, alpha, beta, false, brain, sc, qDepth + 1);
            if (sc.timeUp) return alpha;
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    } else {
        if (standPat <= alpha) return alpha;
        if (standPat < beta) beta = standPat;
        for (const auto& m : b.generateLegalMoves(true)) {
            Board next = b; next.makeMove(m);
            double score = quiescenceSearch(next, alpha, beta, true, brain, sc, qDepth + 1);
            if (sc.timeUp) return beta;
            if (score <= alpha) return alpha;
            if (score < beta) beta = score;
        }
        return beta;
    }
}

bool isRepeatedPosition(const string& key, const vector<string>& history) {
    int count = 0;
    for (const auto& h : history) {
        if (h == key) count++;
    }
    return count >= 1;
}

double minimaxSearch(const Board& b, int depth, double alpha, double beta, bool maximizingWhite, const Brain& brain, vector<string>& pathHistory, SearchControl& sc) {
    sc.nodes++;
    if (sc.checkTime()) return 0.0;

    string key = b.getPositionKey();
    if (isRepeatedPosition(key, pathHistory)) {
        return 0.0;
    }

    if (depth == 0) return quiescenceSearch(b, alpha, beta, maximizingWhite, brain, sc, 0);
    vector<Move> moves = b.generateLegalMoves(false);
    if (moves.empty()) {
        if (b.isInCheck(b.whiteTurn)) return b.whiteTurn ? (-999.0 - depth) : (999.0 + depth);
        return 0.0;
    }

    pathHistory.push_back(key);
    if (maximizingWhite) {
        double maxEval = -1e9;
        for (const auto& m : moves) {
            Board next = b; next.makeMove(m);
            double ev = minimaxSearch(next, depth - 1, alpha, beta, false, brain, pathHistory, sc);
            if (sc.timeUp) { pathHistory.pop_back(); return maxEval; }
            if (ev > maxEval) maxEval = ev;
            if (ev > alpha) alpha = ev;
            if (beta <= alpha) break;
        }
        pathHistory.pop_back();
        return maxEval;
    } else {
        double minEval = 1e9;
        for (const auto& m : moves) {
            Board next = b; next.makeMove(m);
            double ev = minimaxSearch(next, depth - 1, alpha, beta, true, brain, pathHistory, sc);
            if (sc.timeUp) { pathHistory.pop_back(); return minEval; }
            if (ev < minEval) minEval = ev;
            if (ev < beta) beta = ev;
            if (beta <= alpha) break;
        }
        pathHistory.pop_back();
        return minEval;
    }
}

Move findBestMoveAdaptive(const Board& b, Brain& brain, const vector<string>& gameHistory, int timeBudgetMs, int maxDepthLimit) {
    vector<Move> moves = b.generateLegalMoves(false);
    if (moves.empty()) return {-1, -1, -1, -1, 0, false, 0};
    if (moves.size() == 1) return moves[0];

    SearchControl sc;
    sc.startTime = chrono::steady_clock::now();
    sc.maxMillis = timeBudgetMs;
    sc.timeUp = false;
    sc.nodes = 0;

    Move globalBestMove = moves[0];
    double globalBestScore = 0.0;

    // Iterative Deepening: ค่อยๆ เพิ่มความลึกจาก 2 -> 3 -> 4 -> 5 ตามเวลาที่มี
    for (int currentDepth = 2; currentDepth <= maxDepthLimit; currentDepth++) {
        // ย้ายตาเดินที่ดีที่สุดจากรอบก่อนหน้ามาไว้ตัวแรกสุดเพื่อเร่งความเร็ว Alpha-Beta Pruning
        auto it = find(moves.begin(), moves.end(), globalBestMove);
        if (it != moves.end() && it != moves.begin()) {
            rotate(moves.begin(), it, it + 1);
        }

        Move iterBestMove = moves[0];
        double iterBestScore = b.whiteTurn ? -1e9 : 1e9;
        double alpha = -1e9, beta = 1e9;
        vector<string> pathHistory = gameHistory;

        for (const auto& m : moves) {
            Board next = b; next.makeMove(m);
            double score = minimaxSearch(next, currentDepth - 1, alpha, beta, !b.whiteTurn, brain, pathHistory, sc);
            if (sc.timeUp) break;

            if (b.whiteTurn) {
                if (score > iterBestScore) { iterBestScore = score; iterBestMove = m; }
                if (score > alpha) alpha = score;
            } else {
                if (score < iterBestScore) { iterBestScore = score; iterBestMove = m; }
                if (score < beta) beta = score;
            }
        }

        if (!sc.timeUp) {
            globalBestMove = iterBestMove;
            globalBestScore = iterBestScore;
            if (abs(globalBestScore) > 900.0) break; // เจอทางรุกจนแล้ว หยุดคิดทันที
        } else {
            break;
        }
    }

    if (abs(globalBestScore) < 50.0 && globalBestScore != 0.0) {
        Board next = b; next.makeMove(globalBestMove);
        int feats[32];
        double dummy = 0.0;
        int fCnt = extractBoardFeatures(next, feats, dummy);
        brain.trainFromSearch(feats, fCnt, globalBestScore, 0.0015);
    }

    return globalBestMove;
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
    curl_global_init(CURL_GLOBAL_ALL);
    Brain brain;
    const string localBin = "chess_ai_weights.bin";
    if (downloadWeightsFromSupabase(localBin)) {
        brain.loadFromFile(localBin);
    }

    Board board;
    board.reset();
    vector<string> gameHistory;
    gameHistory.push_back(board.getPositionKey());

    string line;
    int movesSinceSync = 0;

    while (getline(cin, line)) {
        istringstream iss(line);
        string cmd;
        iss >> cmd;

        if (cmd == "uci") {
            cout << "id name PersonalSwarmAI_Gen" << brain.gen << "\n";
            cout << "id author CustomSwarm\n";
            cout << "uciok\n" << flush;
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
            board.reset();
            gameHistory.clear();
            gameHistory.push_back(board.getPositionKey());
        } else if (cmd == "position") {
            string sub;
            iss >> sub;
            gameHistory.clear();
            if (sub == "startpos") {
                board.reset();
                gameHistory.push_back(board.getPositionKey());
            } else if (sub == "fen") {
                string fenStr, token;
                while (iss >> token && token != "moves") {
                    if (!fenStr.empty()) fenStr += " ";
                    fenStr += token;
                }
                board.loadFEN(fenStr);
                gameHistory.push_back(board.getPositionKey());
                if (token == "moves") {
                    string mv;
                    while (iss >> mv) {
                        board.applyUCIMove(mv);
                        gameHistory.push_back(board.getPositionKey());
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
                        gameHistory.push_back(board.getPositionKey());
                    }
                }
            }
        } else if (cmd == "go") {
            int wtime = 60000, btime = 60000, winc = 0, binc = 0, movetime = -1;
            string tok;
            while (iss >> tok) {
                if (tok == "wtime") iss >> wtime;
                else if (tok == "btime") iss >> btime;
                else if (tok == "winc") iss >> winc;
                else if (tok == "binc") iss >> binc;
                else if (tok == "movetime") iss >> movetime;
            }

            int timeBudgetMs = 800;
            int maxDepthLimit = 4;

            if (movetime > 0) {
                timeBudgetMs = max(100, movetime - 50);
                maxDepthLimit = (timeBudgetMs >= 1000) ? 5 : 4;
            } else {
                int myTime = board.whiteTurn ? wtime : btime;
                int myInc = board.whiteTurn ? winc : binc;

                if (myTime < 15000) {
                    // เหลือเวลาน้อยกว่า 15 วินาที -> เดินไวสุดขีดกันเวลาหมด
                    timeBudgetMs = 150;
                    maxDepthLimit = 3;
                } else if (myTime < 75000) {
                    // เกม Bullet (1+0, 2+1) -> คิด ~0.3 - 0.5 วินาที (ความลึก 3-4 ชั้น)
                    timeBudgetMs = max(200, (myTime / 45) + (myInc / 2));
                    maxDepthLimit = 4;
                } else if (myTime < 200000) {
                    // เกม Blitz (3+2) -> คิด ~1.0 - 1.5 วินาที (ความลึก 4 ชั้นเต็ม)
                    timeBudgetMs = max(600, (myTime / 40) + (myInc / 2));
                    maxDepthLimit = 4;
                } else {
                    // เกมยาว (5+3, Rapid 10+0 ขึ้นไป) -> คิด ~2.0 - 3.5 วินาที (ความลึกสูงสุด 5 ชั้น!)
                    timeBudgetMs = min(3500, max(1200, (myTime / 35) + (myInc / 2)));
                    maxDepthLimit = 5;
                }
            }

            Move best = findBestMoveAdaptive(board, brain, gameHistory, timeBudgetMs, maxDepthLimit);
            movesSinceSync++;
            if (movesSinceSync >= 15) {
                brain.saveToFile(localBin);
                uploadWeightsToSupabase(localBin);
                movesSinceSync = 0;
            }
            cout << "bestmove " << best.toUCI() << "\n" << flush;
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
