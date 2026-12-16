#include "core/global.h"

namespace MainCmds {
  int analysis(const std::vector<std::string>& args);
  int benchmark(const std::vector<std::string>& args);
  int benchmarknn(const std::vector<std::string>& args);
  int contribute(const std::vector<std::string>& args);
  int evalsgf(const std::vector<std::string>& args);
  int gatekeeper(const std::vector<std::string>& args);
  int genconfig(const std::vector<std::string>& args, const std::string& firstCommand);
  int gtp(const std::vector<std::string>& args);
  int tuner(const std::vector<std::string>& args);
  int match(const std::vector<std::string>& args);
  int selfplay(const std::vector<std::string>& args);

  int testgpuerror(const std::vector<std::string>& args);
  int testbackendreference(const std::vector<std::string>& args);
  int dumponnx(const std::vector<std::string>& args);

  int runtests(const std::vector<std::string>& args);
  int runnncachebench(const std::vector<std::string>& args);
  int benchnncachepolicy(const std::vector<std::string>& args);
  int chdvectordriver(const std::vector<std::string>& args);
  int lockfsprobe(const std::vector<std::string>& args);
  int nncountsdump(const std::vector<std::string>& args);
  int runnncachefrozenbench(const std::vector<std::string>& args);
  int runnncachetwolevelbench(const std::vector<std::string>& args);
  int runnncachecountlogbench(const std::vector<std::string>& args);
  int runnnevalcontainerbench(const std::vector<std::string>& args);
#ifdef KATAGO_NNCACHE_VERIFY_HITS
  // VERIFY BUILDS ONLY -- the hit verifier's seen-red instrument. See runtests.cpp.
  int nncachecorruptpayload(const std::vector<std::string>& args);
#endif
  int runnnlayertests(const std::vector<std::string>& args);
  int runnnontinyboardtest(const std::vector<std::string>& args);
  int runnnsymmetriestest(const std::vector<std::string>& args);
  int runoutputtests(const std::vector<std::string>& args);
  //The two-legged seen-red witness for game/laddercache.h. The "stale" leg is EXPECTED TO DIE;
  //see cpp/tests/laddercachetests.cpp.
  int runladdercachetests(const std::vector<std::string>& args);
  int runsearchtests(const std::vector<std::string>& args);
  int runsearchtestsv3(const std::vector<std::string>& args);
  int runsearchtestsv8(const std::vector<std::string>& args);
  int runsearchtestsv9(const std::vector<std::string>& args);
  int runselfplayinittests(const std::vector<std::string>& args);
  int runselfplayinitstattests(const std::vector<std::string>& args);
  int runsekitrainwritetests(const std::vector<std::string>& args);
  int runnnonmanyposestest(const std::vector<std::string>& args);
  int runnnbatchingtest(const std::vector<std::string>& args);
  int runownershiptests(const std::vector<std::string>& args);
  int runtinynntests(const std::vector<std::string>& args);
  int runnnevalcanarytests(const std::vector<std::string>& args);
  int runonnxmodelfiletests(const std::vector<std::string>& args);
  int runbeginsearchspeedtest(const std::vector<std::string>& args);
  int runownershipspeedtest(const std::vector<std::string>& args);
  int runsleeptest(const std::vector<std::string>& args);
  int runconfigtests(const std::vector<std::string>& args);

  int samplesgfs(const std::vector<std::string>& args);
  int dataminesgfs(const std::vector<std::string>& args);
  int genbook(const std::vector<std::string>& args);
  int writebook(const std::vector<std::string>& args);
  int checkbook(const std::vector<std::string>& args);
  int booktoposes(const std::vector<std::string>& args);
  int comparebooks(const std::vector<std::string>& args);
  int findbookbottlenecks(const std::vector<std::string>& args);
  int mergebookreeval(const std::vector<std::string>& args);
  int writetrainingdata(const std::vector<std::string>& args);

  int trystartposes(const std::vector<std::string>& args);
  int viewstartposes(const std::vector<std::string>& args);
  int checksgfhintpolicy(const std::vector<std::string>& args);
  int genposesfromselfplayinit(const std::vector<std::string>& args);

  int printclockinfo(const std::vector<std::string>& args);
  int sampleinitializations(const std::vector<std::string>& args);
  int evalrandominits(const std::vector<std::string>& args);
  int searchentropyanalysis(const std::vector<std::string>& args);
  int selfplaysurprisedump(const std::vector<std::string>& args);

  int sandbox();
}

namespace Version {
  std::string getKataGoVersion();
  std::string getKataGoVersionForHelp();
  std::string getKataGoVersionFullInfo();
  std::string getGitRevision();
  std::string getGitRevisionWithBackend();
}
