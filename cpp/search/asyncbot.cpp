#include <algorithm>
#include <chrono>

#include "../search/asyncbot.h"

#include "../core/test.h"
#include "../core/timer.h"
#include "../search/reportedsearchvalues.h"

using namespace std;

// A retry after root values are unavailable must have a strictly positive duration.
// With callbackLoopShouldStop false, wait_for releases callbackLock while waiting and reacquires
// it before returning, even when the deadline has already expired. A zero-duration retry can
// immediately re-enter the loop and contend again for controlMutex. The search thread needs that
// mutex to set callbackLoopShouldStop and notify this loop, so repeated immediate reacquisition
// can starve shutdown. The positive minimum prevents zero-delay polling; it does not guarantee
// mutex fairness or establish a hard shutdown-latency bound.
namespace {
class NonZeroRootValuesRetryDelay {
 public:
  static NonZeroRootValuesRetryDelay afterUnavailable(double previousDelaySeconds, double capSeconds) {
    constexpr double MINIMUM_RETRY_SECONDS = 0.001;
    const double nextDelaySeconds = previousDelaySeconds * 1.25 + MINIMUM_RETRY_SECONDS;
    const double boundedDelaySeconds =
      std::max(std::min(nextDelaySeconds,capSeconds),MINIMUM_RETRY_SECONDS);
    return NonZeroRootValuesRetryDelay(std::chrono::duration<double>(boundedDelaySeconds));
  }

  std::chrono::duration<double> duration() const {
    return delay;
  }

 private:
  explicit NonZeroRootValuesRetryDelay(std::chrono::duration<double> delay)
    : delay(delay)
  {}

  std::chrono::duration<double> delay;
};
}

static void searchThreadLoop(AsyncBot* asyncBot, Logger* logger) {
  try {
    asyncBot->internalSearchThreadLoop();
  }
  catch(const exception& e) {
    logger->write(string("ERROR: Async bot thread failed: ") + e.what());
  }
  catch(const string& e) {
    logger->write("ERROR: Async bot thread failed: " + e);
  }
  catch(...) {
    logger->write("ERROR: Async bot thread failed with unexpected throw");
  }
}

AsyncBot::AsyncBot(
  const SearchParams& params,
  NNEvaluator* nnEval,
  Logger* l,
  const string& randSeed
)
  :search(NULL),
   controlMutex(),threadWaitingToSearch(),userWaitingForStop(),searchThread(),
   isRunning(false),isPondering(false),isKilled(false),shouldStopNow(false),
   queuedSearchId(0),queuedOnMove(),timeControls(),searchFactor(1.0),
   analyzeCallbackPeriod(-1),
   analyzeFirstCallbackAfter(-1),
   analyzeCallback(),
   analyzeCallbackVisitTargets(),
   analyzeVisitCallback(),
   searchBegunCallback()
{
  search = new Search(params,nnEval,l,randSeed);
  searchThread = std::thread(searchThreadLoop,this,l);
}

AsyncBot::AsyncBot(
  const SearchParams& params,
  NNEvaluator* nnEval,
  NNEvaluator* humanEval,
  Logger* l,
  const string& randSeed
)
  :search(NULL),
   controlMutex(),threadWaitingToSearch(),userWaitingForStop(),searchThread(),
   isRunning(false),isPondering(false),isKilled(false),shouldStopNow(false),
   queuedSearchId(0),queuedOnMove(),timeControls(),searchFactor(1.0),
   analyzeCallbackPeriod(-1),
   analyzeFirstCallbackAfter(-1),
   analyzeCallback(),
   analyzeCallbackVisitTargets(),
   analyzeVisitCallback(),
   searchBegunCallback()
{
  search = new Search(params,nnEval,humanEval,l,randSeed);
  searchThread = std::thread(searchThreadLoop,this,l);
}

AsyncBot::~AsyncBot() {
  stopAndWait();
  testAssert(!isRunning);
  {
    lock_guard<std::mutex> lock(controlMutex);
    isKilled = true;
  }
  threadWaitingToSearch.notify_all();
  searchThread.join();
  delete search;
}


const Board& AsyncBot::getRootBoard() const {
  return search->rootBoard;
}
const BoardHistory& AsyncBot::getRootHist() const {
  return search->rootHistory;
}
Player AsyncBot::getRootPla() const {
  return search->rootPla;
}
Player AsyncBot::getPlayoutDoublingAdvantagePla() const {
  return search->getPlayoutDoublingAdvantagePla();
}

Search* AsyncBot::getSearchStopAndWait() {
  stopAndWait();
  return search;
}
const Search* AsyncBot::getSearch() const {
  return search;
}
const SearchParams& AsyncBot::getParams() const {
  return search->searchParams;
}

void AsyncBot::setPosition(Player pla, const Board& board, const BoardHistory& history) {
  stopAndWait();
  search->setPosition(pla,board,history);
}
void AsyncBot::setPlayerAndClearHistory(Player pla) {
  stopAndWait();
  search->setPlayerAndClearHistory(pla);
}
void AsyncBot::setPlayerIfNew(Player pla) {
  stopAndWait();
  search->setPlayerIfNew(pla);
}
void AsyncBot::setKomiIfNew(float newKomi) {
  stopAndWait();
  search->setKomiIfNew(newKomi);
}
void AsyncBot::setAvoidMoveUntilByLoc(const std::vector<int>& bVec, const std::vector<int>& wVec) {
  stopAndWait();
  search->setAvoidMoveUntilByLoc(bVec,wVec);
}
void AsyncBot::setAvoidMoveUntilRescaleRoot(bool b) {
  stopAndWait();
  search->setAvoidMoveUntilRescaleRoot(b);
}
void AsyncBot::setRootFocus(const std::vector<Loc>& moves, const std::vector<double>& weights, double prob) {
  search->setRootFocus(moves,weights,prob);
}
void AsyncBot::setRootHintLoc(Loc loc) {
  stopAndWait();
  search->setRootHintLoc(loc);
}
void AsyncBot::setAlwaysIncludeOwnerMap(bool b) {
  stopAndWait();
  search->setAlwaysIncludeOwnerMap(b);
}
void AsyncBot::setCaptureRootPolicyHeads(bool enabled) {
  stopAndWait();
  search->setCaptureRootPolicyHeads(enabled);
}
void AsyncBot::setParams(const SearchParams& params) {
  stopAndWait();
  search->setParams(params);
}
void AsyncBot::setParamsNoClearing(const SearchParams& params) {
  stopAndWait();
  search->setParamsNoClearing(params);
}
void AsyncBot::setCacheAttribution(const NNCacheAttribution& attribution) {
  stopAndWait();
  search->setCacheAttribution(attribution);
}
void AsyncBot::setExternalPatternBonusTable(std::unique_ptr<PatternBonusTable>&& table) {
  stopAndWait();
  search->setExternalPatternBonusTable(std::move(table));
}
void AsyncBot::setCopyOfExternalPatternBonusTable(const std::unique_ptr<PatternBonusTable>& table) {
  stopAndWait();
  search->setCopyOfExternalPatternBonusTable(table);
}
void AsyncBot::setExternalEvalCache(const std::shared_ptr<EvalCacheTable>& cache) {
  stopAndWait();
  search->setExternalEvalCache(cache);
}
void AsyncBot::clearSearch() {
  stopAndWait();
  search->clearSearch();
}
void AsyncBot::clearEvalCache() {
  stopAndWait();
  if(search->evalCache != nullptr)
    search->evalCache->clear();
}

bool AsyncBot::makeMove(Loc moveLoc, Player movePla) {
  stopAndWait();
  return search->makeMove(moveLoc,movePla);
}
bool AsyncBot::makeMove(Loc moveLoc, Player movePla, bool preventEncore) {
  stopAndWait();
  return search->makeMove(moveLoc,movePla,preventEncore);
}

bool AsyncBot::isLegalTolerant(Loc moveLoc, Player movePla) const {
  return search->isLegalTolerant(moveLoc,movePla);
}
bool AsyncBot::isLegalStrict(Loc moveLoc, Player movePla) const {
  return search->isLegalStrict(moveLoc,movePla);
}

void AsyncBot::genMoveAsync(Player movePla, int searchId, const TimeControls& tc, const std::function<void(Loc,int,Search*)>& onMove) {
  genMoveAsync(movePla,searchId,tc,1.0,onMove,nullptr);
}

void AsyncBot::genMoveAsync(Player movePla, int searchId, const TimeControls& tc, double sf, const std::function<void(Loc,int,Search*)>& onMove) {
  genMoveAsync(movePla,searchId,tc,sf,onMove,nullptr);
}

void AsyncBot::genMoveAsync(Player movePla, int searchId, const TimeControls& tc, double sf, const std::function<void(Loc,int,Search*)>& onMove, const std::function<void()>& onSearchBegun) {
  std::unique_lock<std::mutex> lock(controlMutex);
  stopAndWaitAlreadyLocked(lock);
  testAssert(!isRunning);
  if(isKilled)
    return;

  if(movePla != search->rootPla)
    search->setPlayerAndClearHistory(movePla);

  queuedSearchId = searchId;
  queuedOnMove = onMove;
  isRunning = true;
  isPondering = false;
  shouldStopNow = false;
  timeControls = tc;
  searchFactor = sf;
  analyzeCallbackPeriod = -1;
  analyzeFirstCallbackAfter = -1;
  analyzeCallback = nullptr;
  analyzeCallbackVisitTargets.clear();
  analyzeVisitCallback = nullptr;
  searchBegunCallback = onSearchBegun;
  lock.unlock();
  threadWaitingToSearch.notify_all();
}

Loc AsyncBot::genMoveSynchronous(Player movePla, const TimeControls& tc) {
  return genMoveSynchronous(movePla,tc,1.0,nullptr);
}

Loc AsyncBot::genMoveSynchronous(Player movePla, const TimeControls& tc, double sf) {
  return genMoveSynchronous(movePla,tc,sf,nullptr);
}

Loc AsyncBot::genMoveSynchronous(Player movePla, const TimeControls& tc, double sf, const std::function<void()>& onSearchBegun) {
  Loc moveLoc = Board::NULL_LOC;
  std::function<void(Loc,int,Search*)> onMove = [&moveLoc](Loc loc, int searchId, Search* s) noexcept {
    testAssert(searchId == 0);
    (void)s;
    moveLoc = loc;
  };
  genMoveAsync(movePla,0,tc,sf,onMove,onSearchBegun);
  waitForSearchToEnd();
  return moveLoc;
}

void AsyncBot::ponder() {
  ponder(1.0);
}

void AsyncBot::ponder(double sf) {
  std::unique_lock<std::mutex> lock(controlMutex);
  if(isRunning)
    return;
  if(isKilled)
    return;

  queuedSearchId = 0;
  queuedOnMove = nullptr;
  isRunning = true;
  isPondering = true; //True - we are searching on the opponent's turn "for" the opponent's opponent
  shouldStopNow = false;
  timeControls = TimeControls(); //Blank time controls since opponent's clock is running, not ours, so no cap other than searchFactor
  searchFactor = sf;
  analyzeCallbackPeriod = -1;
  analyzeFirstCallbackAfter = -1;
  analyzeCallback = nullptr;
  analyzeCallbackVisitTargets.clear();
  analyzeVisitCallback = nullptr;
  searchBegunCallback = nullptr;
  lock.unlock();
  threadWaitingToSearch.notify_all();
}
void AsyncBot::analyzeAsync(
  Player movePla,
  double sf,
  double callbackPeriod,
  double firstCallbackAfter,
  const std::function<void(const Search* search)>& callback
) {
  std::unique_lock<std::mutex> lock(controlMutex);
  stopAndWaitAlreadyLocked(lock);
  testAssert(!isRunning);
  if(isKilled)
    return;

  if(movePla != search->rootPla)
    search->setPlayerAndClearHistory(movePla);

  queuedSearchId = 0;
  queuedOnMove = nullptr;
  isRunning = true;
  isPondering = false; //This should indeed be false because we are searching for the current player, not the last player we did a regular search for.
  shouldStopNow = false;
  timeControls = TimeControls(); //Blank time controls since no clock is not running, we don't cap search time other than through searchFactor.
  searchFactor = sf;
  analyzeCallbackPeriod = callbackPeriod;
  analyzeFirstCallbackAfter = firstCallbackAfter;
  analyzeCallback = callback;
  analyzeCallbackVisitTargets.clear();
  analyzeVisitCallback = nullptr;
  searchBegunCallback = nullptr;
  lock.unlock();
  threadWaitingToSearch.notify_all();
}

void AsyncBot::genMoveAsyncAnalyze(
  Player movePla,
  int searchId,
  const TimeControls& tc,
  double sf,
  const std::function<void(Loc,int,Search*)>& onMove,
  double callbackPeriod,
  double firstCallbackAfter,
  const std::function<void(const Search* search)>& callback
) {
  genMoveAsyncAnalyze(movePla, searchId, tc, sf, onMove, callbackPeriod, firstCallbackAfter, callback, nullptr);
}

void AsyncBot::genMoveAsyncAnalyze(
  Player movePla,
  int searchId,
  const TimeControls& tc,
  double sf,
  const std::function<void(Loc,int,Search*)>& onMove,
  double callbackPeriod,
  double firstCallbackAfter,
  const std::function<void(const Search* search)>& callback,
  const std::function<void()>& onSearchBegun
) {
  std::unique_lock<std::mutex> lock(controlMutex);
  stopAndWaitAlreadyLocked(lock);
  testAssert(!isRunning);
  if(isKilled)
    return;

  if(movePla != search->rootPla)
    search->setPlayerAndClearHistory(movePla);

  queuedSearchId = searchId;
  queuedOnMove = onMove;
  isRunning = true;
  isPondering = false;
  shouldStopNow = false;
  timeControls = tc;
  searchFactor = sf;
  analyzeCallbackPeriod = callbackPeriod;
  analyzeFirstCallbackAfter = firstCallbackAfter;
  analyzeCallback = callback;
  analyzeCallbackVisitTargets.clear();
  analyzeVisitCallback = nullptr;
  searchBegunCallback = onSearchBegun;
  lock.unlock();
  threadWaitingToSearch.notify_all();
}

Loc AsyncBot::genMoveSynchronousAnalyze(
  Player movePla,
  const TimeControls& tc,
  double sf,
  double callbackPeriod,
  double firstCallbackAfter,
  const std::function<void(const Search* search)>& callback
) {
  return genMoveSynchronousAnalyze(movePla, tc, sf, callbackPeriod, firstCallbackAfter, callback, nullptr);
}

Loc AsyncBot::genMoveSynchronousAnalyze(
  Player movePla,
  const TimeControls& tc,
  double sf,
  double callbackPeriod,
  double firstCallbackAfter,
  const std::function<void(const Search* search)>& callback,
  const std::function<void()>& onSearchBegun
) {
  Loc moveLoc = Board::NULL_LOC;
  std::function<void(Loc,int,Search*)> onMove = [&moveLoc](Loc loc, int searchId, Search* s) noexcept {
    testAssert(searchId == 0);
    (void)s;
    moveLoc = loc;
  };
  genMoveAsyncAnalyze(movePla,0,tc,sf,onMove,callbackPeriod,firstCallbackAfter,callback,onSearchBegun);
  waitForSearchToEnd();
  return moveLoc;
}

Loc AsyncBot::genMoveSynchronousAnalyzeAtVisits(
  Player movePla,
  const TimeControls& tc,
  double sf,
  const vector<int64_t>& visitTargets,
  const function<int64_t(const Search* search)>& callback,
  const function<void()>& onSearchBegun
) {
  testAssert(!visitTargets.empty());
  testAssert(static_cast<bool>(callback));

  Loc moveLoc = Board::NULL_LOC;
  function<void(Loc,int,Search*)> onMove = [&moveLoc](Loc loc, int searchId, Search* s) noexcept {
    testAssert(searchId == 0);
    (void)s;
    moveLoc = loc;
  };

  unique_lock<mutex> lock(controlMutex);
  stopAndWaitAlreadyLocked(lock);
  testAssert(!isRunning);
  if(isKilled)
    return moveLoc;

  if(movePla != search->rootPla)
    search->setPlayerAndClearHistory(movePla);

  queuedSearchId = 0;
  queuedOnMove = onMove;
  isRunning = true;
  isPondering = false;
  shouldStopNow = false;
  timeControls = tc;
  searchFactor = sf;
  analyzeCallbackPeriod = -1;
  analyzeFirstCallbackAfter = -1;
  analyzeCallback = nullptr;
  analyzeCallbackVisitTargets = visitTargets;
  analyzeVisitCallback = callback;
  searchBegunCallback = onSearchBegun;
  search->setRootVisitNotificationThreshold(visitTargets.front());
  lock.unlock();
  threadWaitingToSearch.notify_all();

  waitForSearchToEnd();
  search->setRootVisitNotificationThreshold(-1);
  return moveLoc;
}

void AsyncBot::stopWithoutWait() {
  shouldStopNow.store(true);
}

void AsyncBot::setKilled() {
  lock_guard<std::mutex> lock(controlMutex);
  isKilled = true;
  shouldStopNow.store(true);
  threadWaitingToSearch.notify_all();
}

void AsyncBot::stopAndWait() {
  shouldStopNow.store(true);
  waitForSearchToEnd();
}

void AsyncBot::stopAndWaitAlreadyLocked(std::unique_lock<std::mutex>& lock) {
  shouldStopNow.store(true);
  waitForSearchToEndAlreadyLocked(lock);
}

void AsyncBot::waitForSearchToEnd() {
  std::unique_lock<std::mutex> lock(controlMutex);
  while(isRunning)
    userWaitingForStop.wait(lock);
}

void AsyncBot::waitForSearchToEndAlreadyLocked(std::unique_lock<std::mutex>& lock) {
  while(isRunning)
    userWaitingForStop.wait(lock);
}

void AsyncBot::internalSearchThreadLoop() {
  std::unique_lock<std::mutex> lock(controlMutex);
  while(true) {
    while(!isRunning && !isKilled)
      threadWaitingToSearch.wait(lock);
    if(isKilled) {
      isRunning = false;
      isPondering = false;
      userWaitingForStop.notify_all();
      break;
    }

    const bool pondering = isPondering;
    const TimeControls tc = timeControls;
    double callbackPeriod = analyzeCallbackPeriod;
    double firstCallbackAfter = analyzeFirstCallbackAfter;
    //Make local copies just in case, to simplify thread reasoning for the member fields
    std::function<void(const Search*)> analyzeCallbackLocal = analyzeCallback;
    const vector<int64_t> analyzeCallbackVisitTargetsLocal = analyzeCallbackVisitTargets;
    std::function<int64_t(const Search*)> analyzeVisitCallbackLocal = analyzeVisitCallback;
    std::function<void()> searchBegunCallbackLocal = searchBegunCallback;
    lock.unlock();

    //Make sure we don't feed in absurdly large numbers, this seems to cause wait_for to hang.
    //For a long period, just don't do callbacks.
    if(callbackPeriod >= 10000000)
      callbackPeriod = -1;
    if(firstCallbackAfter >= 10000000) {
      firstCallbackAfter = -1;
      callbackPeriod = -1;
    }

    //Handle search begun and analysis callback loops
    const bool usingVisitCallbackLoop = !analyzeCallbackVisitTargetsLocal.empty() && static_cast<bool>(analyzeVisitCallbackLocal);
    const bool usingCallbackLoop = usingVisitCallbackLoop ||
      ((firstCallbackAfter >= 0 || callbackPeriod >= 0) && static_cast<bool>(analyzeCallbackLocal));

    bool isSearchBegun = false;
    condition_variable callbackLoopWaitingForSearchBegun;
    std::function<void()> searchBegun = [this,usingCallbackLoop,&isSearchBegun,&searchBegunCallbackLocal,&callbackLoopWaitingForSearchBegun]() {
      if(searchBegunCallbackLocal)
        searchBegunCallbackLocal();
      if(usingCallbackLoop) {
        std::lock_guard<std::mutex> callbackLock(controlMutex);
        isSearchBegun = true;
        callbackLoopWaitingForSearchBegun.notify_all();
      }
    };

    condition_variable callbackLoopWaiting;
    atomic<bool> callbackLoopShouldStop(false);
    auto callbackLoop = [this,&isSearchBegun,&callbackLoopWaitingForSearchBegun,callbackPeriod,firstCallbackAfter,
      &analyzeCallbackLocal,&analyzeCallbackVisitTargetsLocal,&analyzeVisitCallbackLocal,
      &callbackLoopWaiting,&callbackLoopShouldStop]() {
      std::unique_lock<std::mutex> callbackLock(controlMutex);
      while(!isSearchBegun) {
        callbackLoopWaitingForSearchBegun.wait(callbackLock);
        if(callbackLoopShouldStop.load())
          return;
      }

      if(!analyzeCallbackVisitTargetsLocal.empty() && analyzeVisitCallbackLocal) {
        size_t nextTargetIdx = 0;
        while(nextTargetIdx < analyzeCallbackVisitTargetsLocal.size()) {
          const int64_t nextTarget = analyzeCallbackVisitTargetsLocal[nextTargetIdx];
          if(search->getRootVisits() < nextTarget) {
            search->setRootVisitNotificationThreshold(nextTarget);
            callbackLock.unlock();
            const bool reachedOrStopped = search->waitForRootVisitThreshold(nextTarget, callbackLoopShouldStop);
            callbackLock.lock();
            if(!reachedOrStopped || callbackLoopShouldStop.load())
              return;
            continue;
          }

          // The callback captures the actual count used by its snapshot and consumes every
          // target at or below that count. Search workers never serialize a response.
          callbackLock.unlock();
          const int64_t snapshotRootVisits = analyzeVisitCallbackLocal(search);
          callbackLock.lock();
          if(callbackLoopShouldStop.load() || snapshotRootVisits < 0)
            return;

          while(nextTargetIdx < analyzeCallbackVisitTargetsLocal.size() &&
                analyzeCallbackVisitTargetsLocal[nextTargetIdx] <= snapshotRootVisits)
            nextTargetIdx++;
        }
        search->setRootVisitNotificationThreshold(-1);
        return;
      }

      double periodToWait = firstCallbackAfter;
      bool gotReportYet = false;
      while(true) {
        if(periodToWait < 0)
          return;

        callbackLoopWaiting.wait_for(
          callbackLock,
          std::chrono::duration<double>(periodToWait),
          [&callbackLoopShouldStop](){return callbackLoopShouldStop.load();}
        );
        if(callbackLoopShouldStop.load())
          return;

        // If the search hasn't yet produced any reportable root values because firstCallbackAfter
        // elapsed before the root NN eval finished, skip callback and re-wait.
        // Use a mild exponential backoff to avoid overly eager busy looping for tiny waits, just in case.
        if(!gotReportYet) {
          ReportedSearchValues unusedVals;
          if(!search->getRootValues(unusedVals)) {
            const double cap = std::max(firstCallbackAfter, (callbackPeriod < 0 ? 1.0 : callbackPeriod));
            const NonZeroRootValuesRetryDelay retryDelay =
              NonZeroRootValuesRetryDelay::afterUnavailable(periodToWait,cap);
            periodToWait = retryDelay.duration().count();
            continue;
          }
          gotReportYet = true;
          periodToWait = callbackPeriod;
        }
        callbackLock.unlock();
        analyzeCallbackLocal(search);
        callbackLock.lock();
      }
    };

    std::thread callbackLoopThread;
    if(usingCallbackLoop) {
      callbackLoopThread = std::thread(callbackLoop);
    }

    std::function<bool()> shouldStopEarly = [this]() noexcept {
      return shouldStopNow.load(std::memory_order_acquire);
    };

    search->runWholeSearch(&searchBegun,&shouldStopEarly,pondering,tc,searchFactor);
    Loc moveLoc = search->getChosenMoveLoc();

    if(usingCallbackLoop) {
      lock.lock();
      callbackLoopShouldStop.store(true);
      callbackLoopWaitingForSearchBegun.notify_all();
      callbackLoopWaiting.notify_all();
      search->wakeRootVisitWaiters();
      lock.unlock();
      callbackLoopThread.join();
      search->setRootVisitNotificationThreshold(-1);
    }

    lock.lock();
    //Call queuedOnMove under the lock just in case
    if(queuedOnMove)
      queuedOnMove(moveLoc,queuedSearchId,search);
    isRunning = false;
    isPondering = false;
    userWaitingForStop.notify_all();
  }
}
