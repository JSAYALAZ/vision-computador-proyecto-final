#define main app_main
#include "main.cpp"
#undef main
int main(int c,char**v){
 preferVendorOpenCL(); cv::ocl::setUseOpenCL(true);
 cv::VideoCapture cap(v[1]); cv::Mat f; cap.read(f);
 serigrafia::SerigrafiaPipeline<cv::Mat> cp; serigrafia::SerigrafiaPipeline<cv::UMat> gp,burn; cv::Mat o; cv::UMat ui,uo,bi,bo;
 cv::UMat big(4000,4000,CV_32F,cv::Scalar(1)),b2;
 auto heat=[&](double s){auto t=Clock::now(); while(std::chrono::duration<double>(Clock::now()-t).count()<s){ cv::GaussianBlur(big,b2,cv::Size(61,61),0); cv::ocl::finish(); }};
 std::ofstream csv(v[2]); csv<<"kernel,bilateral_d,cpu_ms,gpu_ms,speedup,ram_mb\n";
 auto med=[](std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];};
 heat(3);
 for(int k=3;k<=61;k+=4){ serigrafia::Params P; P.kernelK=k; std::vector<double> a,b;
  heat(1.0); for(int i=0;i<3;i++)timeGpu(gp,f,ui,uo,P); for(int i=0;i<15;i++)b.push_back(timeGpu(gp,f,ui,uo,P));
  if(system("nvidia-smi --query-gpu=clocks.sm,pstate --format=csv,noheader >> clk.txt")){}
  auto t=Clock::now(); while(std::chrono::duration<double>(Clock::now()-t).count()<.4)timeCpu(cp,f,o,P);
  for(int i=0;i<15;i++)a.push_back(timeCpu(cp,f,o,P));
  csv<<k<<","<<P.bilateralD<<","<<med(a)<<","<<med(b)<<","<<med(a)/med(b)<<","<<metrics::ramMB()<<"\n"; }
}
