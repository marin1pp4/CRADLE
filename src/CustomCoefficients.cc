#include "CRADLE/CustomCoefficients.hh"

#include <stdexcept>
#include <string>
#include <cmath>
#include <memory>
#include <unordered_map>

#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>

#include "exprtk.hpp"
#include "CRADLE/Utilities.hh"
#include "CRADLE/Polarisation.hh"


namespace CRADLE {
namespace customcoefficients {

std::string GetCustomCoefficientExpression(
    const std::string& filename,
    const std::string& transition,
    const std::string& coefficient)
{
    boost::property_tree::ptree tree;
    boost::property_tree::read_json(filename, tree);
    const std::string path = transition + "." + coefficient;

    return tree.get<std::string>(path, "");
}


// An ExprTk expression stores references to its registered variables.
// Keep the variables, symbol table and compiled expression alive together.
namespace {

class CompiledCoefficient {
public:
    explicit CompiledCoefficient(const std::string& source)
    {
        // Energy and nuclear parameters
        symbolTable_.add_variable("Ee", ctx_.Ee);
        symbolTable_.add_variable("rho", ctx_.rho);
        symbolTable_.add_variable("rM", ctx_.rM);
        symbolTable_.add_variable("mf", ctx_.mf);
        symbolTable_.add_variable("mgt", ctx_.mgt);
        symbolTable_.add_variable("ji", ctx_.ji);
        symbolTable_.add_variable("jf", ctx_.jf);
        symbolTable_.add_variable("Z", ctx_.Z);
        symbolTable_.add_variable("betaType", ctx_.betaType);
        symbolTable_.add_variable("xi", ctx_.xi);
        symbolTable_.add_variable("gamma", ctx_.gamma);
        symbolTable_.add_variable("gammaRatio", ctx_.gammaRatio);
        symbolTable_.add_variable("coulombCorr", ctx_.coulombCorr);
        symbolTable_.add_variable("bigLambda", ctx_.bigLambda);
        symbolTable_.add_variable("smallLambda", ctx_.smallLambda);

        // --------------------------------------------------------
        // Coupling constants: real components
        // --------------------------------------------------------

        // Short names are aliases for the real components.
        // This preserves the behavior of the original function.
        symbolTable_.add_variable("CS", CS_re_);
        symbolTable_.add_variable("CSP", CSP_re_);
        symbolTable_.add_variable("CV", CV_re_);
        symbolTable_.add_variable("CVP", CVP_re_);
        symbolTable_.add_variable("CT", CT_re_);
        symbolTable_.add_variable("CTP", CTP_re_);
        symbolTable_.add_variable("CA", CA_re_);
        symbolTable_.add_variable("CAP", CAP_re_);

        // Explicit real components
        symbolTable_.add_variable("CS_re", CS_re_);
        symbolTable_.add_variable("CSP_re", CSP_re_);
        symbolTable_.add_variable("CV_re", CV_re_);
        symbolTable_.add_variable("CVP_re", CVP_re_);
        symbolTable_.add_variable("CT_re", CT_re_);
        symbolTable_.add_variable("CTP_re", CTP_re_);
        symbolTable_.add_variable("CA_re", CA_re_);
        symbolTable_.add_variable("CAP_re", CAP_re_);

        // --------------------------------------------------------
        // Coupling constants: imaginary components
        // --------------------------------------------------------
        symbolTable_.add_variable("CS_im", CS_im_);
        symbolTable_.add_variable("CSP_im", CSP_im_);
        symbolTable_.add_variable("CV_im", CV_im_);
        symbolTable_.add_variable("CVP_im", CVP_im_);
        symbolTable_.add_variable("CT_im", CT_im_);
        symbolTable_.add_variable("CTP_im", CTP_im_);
        symbolTable_.add_variable("CA_im", CA_im_);
        symbolTable_.add_variable("CAP_im", CAP_im_);

        expression_.register_symbol_table(symbolTable_);
        exprtk::parser<double> parser;
        if (!parser.compile(source, expression_)) {
            throw std::runtime_error(
                "Could not compile custom coefficient expression: " + source);
        }
    }

    CompiledCoefficient(const CompiledCoefficient&) = delete;
    CompiledCoefficient& operator=(const CompiledCoefficient&) = delete;
    CompiledCoefficient(CompiledCoefficient&&) = delete;
    CompiledCoefficient& operator=(CompiledCoefficient&&) = delete;

    double Evaluate(const CustomCoefficientContext& ctx)
    {
        ctx_ = ctx;
        CS_re_ = ctx.CS.real();
        CS_im_ = ctx.CS.imag();
        CSP_re_ = ctx.CSP.real();
        CSP_im_ = ctx.CSP.imag();
        CV_re_ = ctx.CV.real();
        CV_im_ = ctx.CV.imag();
        CVP_re_ = ctx.CVP.real();
        CVP_im_ = ctx.CVP.imag();
        CT_re_ = ctx.CT.real();
        CT_im_ = ctx.CT.imag();
        CTP_re_ = ctx.CTP.real();
        CTP_im_ = ctx.CTP.imag();
        CA_re_ = ctx.CA.real();
        CA_im_ = ctx.CA.imag();
        CAP_re_ = ctx.CAP.real();
        CAP_im_ = ctx.CAP.imag();
        return expression_.value();
    }

private:
    // This object must stay at a fixed address after registering its members.
    CustomCoefficientContext ctx_;
    double CS_re_ = 0.0;
    double CS_im_ = 0.0;
    double CSP_re_ = 0.0;
    double CSP_im_ = 0.0;
    double CV_re_ = 0.0;
    double CV_im_ = 0.0;
    double CVP_re_ = 0.0;
    double CVP_im_ = 0.0;
    double CT_re_ = 0.0;
    double CT_im_ = 0.0;
    double CTP_re_ = 0.0;
    double CTP_im_ = 0.0;
    double CA_re_ = 0.0;
    double CA_im_ = 0.0;
    double CAP_re_ = 0.0;
    double CAP_im_ = 0.0;
    // Destruction order is reversed: expression, symbol table, values.
    exprtk::symbol_table<double> symbolTable_;
    exprtk::expression<double> expression_;
};

} // anonymous namespace


double EvaluateCustomCoefficient(
    const std::string& expressionString,
    const CustomCoefficientContext& ctx)
{
    // Each worker thread owns its contexts: no mutable ExprTk state is shared.
    // A unique_ptr keeps the registered variables at stable addresses even if
    // the unordered_map is rehashed by insertion of another expression.
    thread_local std::unordered_map<
        std::string, std::unique_ptr<CompiledCoefficient>> cache;

    auto it = cache.find(expressionString);
    if (it == cache.end()) {
        std::unique_ptr<CompiledCoefficient> compiled(
            new CompiledCoefficient(expressionString));
        it = cache.emplace(expressionString, std::move(compiled)).first;
    }
    return it->second->Evaluate(ctx);
}


// ============================================================
// Evaluate beta-decay correlation coefficients
// ============================================================

CorrelationCoefficients EvaluateCorrelationCoefficients(
    double Ee,
    const CustomCoefficientContext& ctx,
    const BetaTransitionParameters& parameters,
    const CustomCoefficientExpressions& expressions)
{
    // --------------------------------------------------------
    // 1. Prepare the energy-dependent context
    // --------------------------------------------------------
    CustomCoefficientContext localCtx = ctx;

    localCtx.Ee = Ee;
    const double m_e = utilities::EMASSC2;
    localCtx.gammaRatio = localCtx.gamma * m_e / Ee;
    localCtx.coulombCorr = utilities::FINESTRUCTURE * localCtx.Z / std::sqrt(Ee * Ee / (m_e * m_e) - 1.0);

    // --------------------------------------------------------
    // 2. Extract nuclear parameters and coupling constants
    // --------------------------------------------------------
    const double mf = localCtx.mf;
    const double mgt = localCtx.mgt;
    const double ji = localCtx.ji;
    const double jf = localCtx.jf;
    const double Z = localCtx.Z;
    const int betaType = static_cast<int>(localCtx.betaType);
    const auto& CS  = localCtx.CS;
    const auto& CSP = localCtx.CSP;
    const auto& CV  = localCtx.CV;
    const auto& CVP = localCtx.CVP;
    const auto& CT  = localCtx.CT;
    const auto& CTP = localCtx.CTP;
    const auto& CA  = localCtx.CA;
    const auto& CAP = localCtx.CAP;

    // --------------------------------------------------------
    // 3. Calculate standard correlation coefficients
    // --------------------------------------------------------
    CorrelationCoefficients coeff;

    if (parameters.calculationMode == CoefficientCalculationMode::LegacyReal) {

        coeff.a = utilities::CalculateBetaNeutrinoAsymmetry(
            CS.real(), CSP.real(), CT.real(),
            CTP.real(), CV.real(), CVP.real(),
            CA.real(), CAP.real(),
            mf, mgt,
            parameters.a_conf,
            parameters.b_conf
        );

        coeff.b = utilities::CalculateFierz(
            CS.real(), CSP.real(), CT.real(),
            CTP.real(), CV.real(), CVP.real(),
            CA.real(), CAP.real(),
            mf, mgt,
            parameters.a_conf,
            parameters.b_conf
        );

        } else {

            coeff.a = utilities::CalculateBetaNeutrinoAsymmetry(
                CS, CSP, CT, CTP,
                CV, CVP, CA, CAP,
                mf, mgt,
                parameters.a_conf,
                parameters.b_conf,
                Ee, Z, betaType
            );

            coeff.b = utilities::CalculateFierz(
                CS, CSP, CT, CTP,
                CV, CVP, CA, CAP,
                mf, mgt,
                parameters.a_conf,
                parameters.b_conf,
                Z, betaType
            );
        }

    // Spin-dependent coefficients
    if (ji > 0.0) {

        coeff.A = polarisation::CalculateBetaAssymetry(
            CS, CSP, CT, CTP,
            CV, CVP, CA, CAP,
            mf, mgt,
            ji, jf,
            betaType, Z, Ee
        );

        coeff.B = polarisation::CalculateNeutrinoAssymetry(
            CS, CSP, CT, CTP,
            CV, CVP, CA, CAP,
            mf, mgt,
            ji, jf,
            betaType, Z, Ee
        );

        coeff.D = polarisation::CalculateDTripleCorrelation(
            CS, CSP, CT, CTP,
            CV, CVP, CA, CAP,
            mf, mgt,
            ji, jf,
            betaType, Z, Ee
        );

        if (ji > 0.5) {

            coeff.c = polarisation::CalculateAlignmentCorrelation(
                CS, CSP, CT, CTP,
                CV, CVP, CA, CAP,
                mf, mgt,
                ji, jf,
                betaType, Z, Ee
            );
        }
    }

    // --------------------------------------------------------
    // 4. Apply custom coefficient expressions
    // --------------------------------------------------------
    if (!expressions.a.empty()) {
        coeff.a = EvaluateCustomCoefficient(expressions.a, localCtx);
    }

    if (!expressions.b.empty()) {
        coeff.b = EvaluateCustomCoefficient(expressions.b, localCtx);
    }

    if (ji > 0.0) {

        if (ji > 0.5 && !expressions.c.empty()) {
            coeff.c = EvaluateCustomCoefficient(expressions.c, localCtx);
        }

        if (!expressions.A.empty()) {
            coeff.A = EvaluateCustomCoefficient(expressions.A, localCtx);
        }

        if (!expressions.B.empty()) {
            coeff.B = EvaluateCustomCoefficient(expressions.B, localCtx);
        }

        // Preserve the existing CRADLE++ restriction
        if (ji == jf && !expressions.D.empty()) {
            coeff.D = EvaluateCustomCoefficient(expressions.D, localCtx);
        }
    }

    // --------------------------------------------------------
    // 5. Apply polarization and alignment factors
    // --------------------------------------------------------
    coeff.c *= -parameters.alignment;
    coeff.A *= parameters.polMag;
    coeff.B *= parameters.polMag;
    coeff.D *= parameters.polMag;

    return coeff;
}


} // namespace customcoefficients
} // namespace CRADLE
