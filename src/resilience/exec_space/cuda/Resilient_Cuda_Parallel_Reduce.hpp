/*
 *
 *                        Kokkos v. 3.0
 *       Copyright (2020) National Technology & Engineering
 *               Solutions of Sandia, LLC (NTESS).
 *
 * Under the terms of Contract DE-NA0003525 with NTESS,
 * the U.S. Government retains certain rights in this software.
 *
 * Kokkos is licensed under 3-clause BSD terms of use:
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met:
 *
 * 1. Redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the Corporation nor the names of the
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY NTESS "AS IS" AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL NTESS OR THE
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * Questions? Contact Christian R. Trott (crtrott@sandia.gov)
 */

#ifndef INC_RESILIENCE_CUDA_PARALLEL_REDUCE_HPP
#define INC_RESILIENCE_CUDA_PARALLEL_REDUCE_HPP

#include <Kokkos_Macros.hpp>
#include "resilience/ErrorHandler.hpp"

#if defined(KOKKOS_ENABLE_CUDA)
#include <iostream>

#include <Kokkos_Core.hpp>

#include "Resilient_Cuda_Subscriber.hpp"
#include "Resilient_Cuda_Error_Injector.hpp"
#include "Resilient_Cuda_Duplicate_Map_Traversals.hpp"

//#if 0

namespace Kokkos {
namespace Impl {

template <class CombinedFunctorReducerType, class... Traits>
class ParallelReduce< CombinedFunctorReducerType
                    , Kokkos::RangePolicy< Traits... >
                    , KokkosResilience::ResCuda>{

 private:
  using Policy          = Kokkos::RangePolicy<Traits...>;
  using WorkTag         = typename Policy::work_tag;
  using LaunchBounds    = typename Policy::launch_bounds;
  using Member          = typename Policy::member_type;
  using StaticBatchSize = typename Policy::static_batch_size;

  const CombinedFunctorReducerType m_functor_reducer;
  const Policy m_policy;
  using surrogate_policy = Kokkos::RangePolicy < Kokkos::Cuda, WorkTag, LaunchBounds >;

  ParallelReduce() = delete;
  ParallelReduce & operator = ( const ParallelReduce & ) = delete;
  
  struct ReduceResultCombinerBase
  {

    virtual ~ReduceResultCombinerBase() = default;	  
#ifdef KR_TRIPLE_MODULAR_REDUNDANCY	  
    // A pure virtual function, given a functor reference (from the constructor)
    virtual void execute_resilient_reduction( const CombinedFunctorReducerType &f
                                            , const CombinedFunctorReducerType &f0
                                            , const CombinedFunctorReducerType &f1
                                            , const surrogate_policy & pass_policy) = 0;
#endif

    virtual bool combine_reducers () = 0;
  };

  // Unique pointer to combinerbase struct
  std::unique_ptr<ReduceResultCombinerBase> m_combiner;

  template< typename ViewType >
  struct ReduceResultCombiner : ReduceResultCombinerBase
  {
    //create managed views to get duplicates for the reduction
    using ManagedViewType = Kokkos::View<typename ViewType::data_type
                            , typename ViewType::array_layout
                            , Kokkos::Cuda>;

    static ManagedViewType create_managed_view(ViewType reducer_view, int duplicate_count) {

      std::stringstream label_ss;
      label_ss << reducer_view.label() << duplicate_count;
      return ManagedViewType(label_ss.str(), reducer_view.layout());

    }

    ReduceResultCombiner( ViewType reducer_view )
    {
      original = reducer_view;
      reducer_copy[0] = create_managed_view (reducer_view, 0);
      reducer_copy[1] = create_managed_view (reducer_view, 1);
    }

    ManagedViewType reducer_copy[2];
    ViewType original;

#ifdef KR_TRIPLE_MODULAR_REDUNDANCY
 
    void execute_resilient_reduction( const CombinedFunctorReducerType &f
                                    , const CombinedFunctorReducerType &f0
                                    , const CombinedFunctorReducerType &f1
                                    , const surrogate_policy & pass_policy) override
    {

      Impl::ParallelReduce< decltype(m_functor_reducer), surrogate_policy, Kokkos::Cuda > closure1{ f, pass_policy, original };
      Impl::ParallelReduce< decltype(m_functor_reducer), surrogate_policy, Kokkos::Cuda > closure2{ f0, pass_policy, reducer_copy[0] };
      Impl::ParallelReduce< decltype(m_functor_reducer), surrogate_policy, Kokkos::Cuda > closure3{ f1, pass_policy, reducer_copy[1] };

      closure1.execute();
      closure2.execute();
      closure3.execute();

    }

#endif

    //resiliency on just the reducers
    bool combine_reducers () {

      using EqualityType = KokkosResilience::CheckDuplicateEquality<typename ViewType::value_type>;
      EqualityType check_equality;

      bool success = true;
      auto h_original = Kokkos::create_mirror( original );
      auto h_copy0 = Kokkos::create_mirror( reducer_copy[0] );
      auto h_copy1 = Kokkos::create_mirror( reducer_copy[1] );

      Kokkos::deep_copy(Kokkos::Cuda(), h_original, original);
      Kokkos::deep_copy(Kokkos::Cuda(), h_copy0, reducer_copy[0]);
      Kokkos::deep_copy(Kokkos::Cuda(), h_copy1, reducer_copy[1]);

      Kokkos::fence();

      if (check_equality.compare(h_copy0(), h_original()))
        return success;
      if (check_equality.compare(h_copy1(), h_original())) 
        return success;
      if (check_equality.compare(h_copy0(), h_copy1())){ // just need 2 that are the same
        h_original() = h_copy0();
	Kokkos::deep_copy (original, h_original);
        return success;
      }
        //No match found, all three executions return different number
      success = false;
      return success;
    }
  };

 public:
  void execute() {

    bool success = 0; //! This bool indicates that all views successfully reached a consensus.
    surrogate_policy pass_policy;

#ifdef KR_TRIPLE_MODULAR_REDUNDANCY

    pass_policy = surrogate_policy(m_policy.begin(), m_policy.end());
    
    KokkosResilience::ResilientDuplicatesSubscriber::resilient_duplicate_counter = 1;
    auto m_functor_reducer_0 = m_functor_reducer;
    KokkosResilience::ResilientDuplicatesSubscriber::resilient_duplicate_counter = 2;    
    auto m_functor_reducer_1 = m_functor_reducer;
    KokkosResilience::ResilientDuplicatesSubscriber::resilient_duplicate_counter = 0;

    m_combiner->execute_resilient_reduction(m_functor_reducer, m_functor_reducer_0, m_functor_reducer_1, pass_policy);

#if defined KR_ERROR_INJECTION
    Kokkos::fence();
    const auto start{std::chrono::steady_clock::now()};
    KokkosResilience::inject_error_duplicates();
    Kokkos::fence();
    const auto stop{std::chrono::steady_clock::now()};
    KokkosResilience::ErrorInjectionTracking::elapsed_seconds = (std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start));
    KokkosResilience::ErrorInjectionTracking::total_error_time += KokkosResilience::ErrorInjectionTracking::elapsed_seconds;
#endif
    
    success = m_combiner->combine_reducers();
    if(!success){
      // Abort if no agreement in reduction
      auto &handler = KokkosResilience::get_unrecoverable_data_corruption_handler();
      handler(0);
    }

    Kokkos::fence();
    const auto pforcomstart{std::chrono::steady_clock::now()};
    success = KokkosResilience::combine_resilient_duplicates();
    Kokkos::fence();
    const auto pforcomstop{std::chrono::steady_clock::now()};
    KokkosResilience::CombinerTracking::combiner_seconds += (std::chrono::duration_cast<std::chrono::nanoseconds>(pforcomstop - pforcomstart));

    // Does not clear the cache map, user must clear cache map before Kokkos::finalize()
    KokkosResilience::clear_duplicates_map();

#endif

    if(success==0){
      // Abort if no agreement in duplicates
      auto &handler = KokkosResilience::get_unrecoverable_data_corruption_handler();
      handler(0);
    }
  } //execute

  template < class ViewType >
  inline ParallelReduce( const CombinedFunctorReducerType& arg_functor_reducer
                       , Policy arg_policy
                       , const ViewType& arg_view)
                       : m_functor_reducer(arg_functor_reducer)
                       , m_policy (arg_policy)
  {
    m_combiner = std::make_unique<ReduceResultCombiner< ViewType > >(arg_view);
  }

};// range policy implementation

} //namespace Impl
} //namespace Kokkos
//#endif

#endif // KOKKOS_ENABLE_CUDA
#endif // INC_RESILIENT_CUDA_PARALLEL_REDUCE_HPP
