package minicpbp.examples;

import static minicpbp.cp.Factory.among;
import static minicpbp.cp.Factory.makeIntVar;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import jep.Jep;
import jep.JepException;
import jep.SharedInterpreter;
import minicpbp.cp.Factory;
import minicpbp.engine.core.Constraint;
import minicpbp.engine.core.IntVar;
import minicpbp.engine.core.Solver;
import minicpbp.util.exception.InconsistencyException;

public class rhythmPatterns {
    public static int nbVar = 128;
    public static int nbVarPerBar = 16;
    public static int nbBar = nbVar / nbVarPerBar;
    public static int nbVal = 3;
    public static int onSetToken = 2;
    public static double[][] sectionPositionsRhythm;
    public static double[][] sectionPositionsPitch; 
    public static double[][] sectionPositionsInterval;
    public static double oracleWeight = 1;

    public static void main(String[] args) {
        redirectStdout();
        int seed = Integer.parseInt(args[0]);
        String filename = args[1];

        try (Jep jepInterpreter = new SharedInterpreter()){
            // Get the current working directory and construct Python path
            // We're in minicpbp/, so getParent() gives us the parent directory (CMT_CPBP_Clean)
            String userDirectory = Paths.get("").toAbsolutePath().getParent().toString();
            String pythonPath = userDirectory.replace("\\", "/");
            
            jepInterpreter.eval("import os");
            jepInterpreter.set("python_path", pythonPath);
            jepInterpreter.eval("os.chdir(python_path)");
            jepInterpreter.eval("import sys");

            String projectRoot = "C:/Users/lcdem/OneDrive/Documents/Polytechnique/Maitrise/Recherche/CMT_CPBP/CMT_CPBP_Clean";
            jepInterpreter.set("project_root", projectRoot);
            jepInterpreter.eval("os.chdir(project_root)");
            jepInterpreter.exec("if project_root not in sys.path:\n\t sys.path.insert(0, project_root)");
            Object pySysPath = jepInterpreter.getValue("sys.path");
            System.out.println("=> Python sys.path now contains:");
            System.out.println(pySysPath);
            jepInterpreter.eval("import cmt_methods");      

            jepInterpreter.set("seed", seed);
            jepInterpreter.eval("model, rhythm_result, chord_hidden = cmt_methods.initialization(seed)");
            Object model = jepInterpreter.getValue("model");
            Object rhythm_result = jepInterpreter.getValue("rhythm_result");
            Object chord_hidden = jepInterpreter.getValue("chord_hidden");
            // jepInterpreter.eval("nb_samples = cmt_methods.get_nb_samples(rhythm_result)");
            
            int nbSamples = 1;


            for (int sample = 0; sample < nbSamples; sample++) {
                sectionPositionsRhythm = readSections("rhythms"); //new double[][]{ }; //{ 0, 0.0625, 0.25, 0.3125 } new double[][] {}; //readSections("rhythms"); // début - fin new double[][]{{0.0, 0.1875, 0.25, 0.4375}}; 
                sectionPositionsPitch = readSections("notes"); //new double[][] {}; //readSections("notes"); // new double[][]{{0.625, 0.75, 0.875, 1.0}, {0.5, 0.5625, 0.75, 0.8125}};
                sectionPositionsInterval = readSections("intervals"); //new double[][] {}; //readSections("intervals"); //{{ 0.625, 0.75 }, {0.875, 1}}; new double[][]{{0.625, 0.75, 0.875, 1.0}, {0.5, 0.5625, 0.75, 0.8125}};
                
                jepInterpreter.set("sample", sample);

                // Create the solver
                Solver cp = Factory.makeSolver();

                IntVar[] x = new IntVar[nbVar];
                for (int i = 0; i < nbVar; i++) {
                    x[i] = makeIntVar(cp, 0, nbVal - 1);
                    x[i].setName("x" + "[" + i + "]");
                }
                
                create_constraints(cp, x);
                
                for (int tokenIdx = 0; tokenIdx < nbVar; tokenIdx++){
                    // Get marginals from CMT layers
                    jepInterpreter.set("model", model);
                    
                    jepInterpreter.set("rhythm_result", rhythm_result);

                    System.out.println("rhythm_result");
                    System.out.println(rhythm_result);
                    System.out.println(rhythm_result.toString());
                    
                    jepInterpreter.set("chord_hidden", chord_hidden);
                    jepInterpreter.set("token_idx", tokenIdx);
                    System.out.println(java.time.LocalDateTime.now());
                    
                    jepInterpreter.eval("cmt_probs = cmt_methods.decoding_rhythm(model, token_idx, rhythm_result, chord_hidden, seed)");
                    Object cmt_probs = jepInterpreter.getValue("cmt_probs");
                    // Object top3 = jepInterpreter.getValue("top3");

                    System.out.println("cmt_probs");
                    System.out.println(cmt_probs);
                    System.out.println(cmt_probs.toString());

                    float[] cmtProbDist = new float[nbVal];
                    System.out.println("CMT probabilities, jeton " + tokenIdx);
                    for(int i = 0; i < nbVal; i++) {
                        jepInterpreter.set("i", i);
                        jepInterpreter.eval("prob_single_value = cmt_methods.get_single_CMT_prob(cmt_probs, sample, i)");
                        Double probSingleValueDouble = (Double) jepInterpreter.getValue("prob_single_value");
                        cmtProbDist[i] = probSingleValueDouble.floatValue();
                        System.out.print(cmtProbDist[i]+" ");
                    }
                    System.out.println();
                    // if(tokenIdx == 6) {

                    
                    jepInterpreter.set("sample", sample);
                    
                    jepInterpreter.eval("prev = cmt_methods.get_prefixed_rhythm_values(rhythm_result)");
                    List<?> prev = (List<?>) jepInterpreter.getValue("prev");                   
                    int[] previouslyFixedTokens = new int[tokenIdx];
                    for(int i = 0; i < tokenIdx; i++) {
                        // JEP returns Long, so convert to int
                        Long val = (Long) prev.get(i);
                        previouslyFixedTokens[i] = val.intValue();
                    }
                    
                    double[] marginals = get_marginals(cp, x, tokenIdx, cmtProbDist, previouslyFixedTokens);
                    
                    // if(tokenIdx == 0 || tokenIdx == 32) {
                    //     System.out.println("Domaine du jeton: " + tokenIdx);
                    //     System.out.println(x[tokenIdx].toString());
                    // }

                    //jepInterpreter.set("probs", marginals);
                    jepInterpreter.set("marginals", marginals);
                    // jepInterpreter.set("cmt_probs", cmt_probs);
                    jepInterpreter.eval("rhythm_result = cmt_methods.sample_token(token_idx, marginals, cmt_probs, rhythm_result, seed)");
                    rhythm_result = jepInterpreter.getValue("rhythm_result");
                    
                    // jepInterpreter.eval("prev = cmt_methods.get_prefixed_rhythm_values(rhythm_result)");
                    // List<Integer> prev = (List<Integer>) jepInterpreter.getValue("prev");
                    // String ts = rhythm_result.toString();
                    // String token_string = tensorString.substring(9, ts.length()-3).replaceAll("\\s", "");
                    // List<String> tok = Arrays.asList(token_string.split(","));
                }
                System.out.println("Tableau");
                for (int i = 0; i < nbVar; i++) {
                    System.out.print(x[i] + " ");
                }

                // int[] previouslyFixedTokens = new int[tokenIdx];
                    
                // previouslyFixedTokens[i] = Integer.parseInt(tok.get(tokenIdx));
                    

                // x[tokenIdx].assign(Integer.parseInt(tok.get(tokenIdx)));
            }
            FileWriter fileWriter = new FileWriter("minicpbp/src/main/java/minicpbp/examples/data/MusicCP/results_rhythm.txt", false);
            for (int i = 0; i < nbVar; i++) {
                jepInterpreter.set("index", i);
                jepInterpreter.eval("rhythm_result_token = cmt_methods.tensor_values_by_index(rhythm_result, index)");
                Double result_value_double = (Double) jepInterpreter.getValue("rhythm_result_token");
                fileWriter.write(result_value_double + " ");
            }
            fileWriter.close();
            jepInterpreter.close();
            //jepInterpreter.eval("os.chdir(\"/home/lidem/projects/def-pesantg/lidem/CMT_CPBP/minicpbp/src/main/java/\")");

        }
        catch (JepException e) {
           System.err.println("Error : " + e.getMessage()) ;
           e.printStackTrace();
           System.exit(1) ;
        }
        catch (InconsistencyException e) {
            System.err.println("Error for file: " + filename + " --> " + e.getMessage()) ;
            e.printStackTrace();
            System.exit(2) ;
        }
        catch (Exception e) {
            System.err.println("Error 1: " + e.getMessage()) ;
            e.printStackTrace();
            
            System.exit(1) ;
        }  
    }

    public static void create_constraints(Solver cp, IntVar[] x) {

        // cp.post(Factory.equal(x[2], x[34]));
        for (int i = 0; i < sectionPositionsRhythm.length; i++) {
            int start_sec1 = (int) Math.round(sectionPositionsRhythm[i][0] * nbVar);
            int end_sec1 = (int) Math.round(sectionPositionsRhythm[i][1] * nbVar);
            int start_sec2 = (int) Math.round(sectionPositionsRhythm[i][2] * nbVar);

            
            for (int k = start_sec1, m = start_sec2; k < end_sec1; k++, m++) {
                cp.post(Factory.equal(x[k], x[m]));
            
            }
        }
        for (int i = 0; i < sectionPositionsPitch.length; i++) {
            int start_sec1 = (int) Math.round(sectionPositionsPitch[i][0] * nbVar);
            int end_sec1 = (int) Math.round(sectionPositionsPitch[i][1] * nbVar);
            int start_sec2 = (int) Math.round(sectionPositionsPitch[i][2] * nbVar);
            int end_sec2 = (int) Math.round(sectionPositionsPitch[i][3] * nbVar);
            
            IntVar[] subArray1 = Arrays.copyOfRange(x, start_sec1, end_sec1);
            IntVar[] subArray2 = Arrays.copyOfRange(x, start_sec2, end_sec2);
            IntVar o = makeIntVar(cp, 0, subArray1.length);
            cp.post(among(subArray1, onSetToken, o));
            cp.post(among(subArray2, onSetToken, o));
            
        }
        for (int i = 0; i < sectionPositionsInterval.length; i++) {
            
            int start_sec1 = (int) Math.round(sectionPositionsInterval[i][0] * nbVar);
            int end_sec1 = (int) Math.round(sectionPositionsInterval[i][1] * nbVar);
            int start_sec2 = (int) Math.round(sectionPositionsInterval[i][2] * nbVar);
            int end_sec2 = (int) Math.round(sectionPositionsInterval[i][3] * nbVar);
            
            IntVar[] subArray1 = Arrays.copyOfRange(x, start_sec1, end_sec1);
            IntVar[] subArray2 = Arrays.copyOfRange(x, start_sec2, end_sec2);
            IntVar o = makeIntVar(cp, 0, subArray1.length);
            try{
                cp.post(among(subArray1, onSetToken, o));
                cp.post(among(subArray2, onSetToken, o));

            } catch (Exception e) {
                System.err.println("Error : " + e.getMessage()) ;
                for (int p = 0; p < sectionPositionsInterval.length; p++) {
                    for (int g = 0; g < sectionPositionsInterval.length; g++) {
                        System.err.print(sectionPositionsInterval[p][g] + " ");
                    }
                }
                e.printStackTrace();
                System.exit(1) ;
            }
            
        }

        int nbStates = 3;
        int[][] transitions = new int[nbStates][nbVal];

        transitions[0][0] = 0; 
        transitions[0][1] = -1;
        transitions[0][2] = 1; 

        transitions[1][0] = 0; 
        transitions[1][1] = 2; 
        transitions[1][2] = 1; 

        transitions[2][0] = 0; 
        transitions[2][1] = 2; 
        transitions[2][2] = 1; 
        int initialState = 0;
        List<Integer> acceptingStates = new ArrayList<>(); // Dans ce cas, tous les états peuvent être acceptants
        acceptingStates.add(0);
        acceptingStates.add(1);
        acceptingStates.add(2);
        // cp.post(Factory.regular(x, transitions, initialState, acceptingStates));
    }

    public static double[] get_marginals(Solver cp, IntVar[] x, int tokenIdx, float[] CMTProbDistribution, int[] previouslyFixedTokens) {
        try {
            // if(tokenIdx == 0 || tokenIdx == 32){
            //     System.out.println("Domaine du jeton AVANT INIT: " + tokenIdx);
            //     System.out.println(x[tokenIdx].toString());
            // }
            initVar(x, nbVar, nbVal, tokenIdx, previouslyFixedTokens, CMTProbDistribution);
            // if(tokenIdx == 0 || tokenIdx == 32){
            //     System.out.println("Domaine du jeton APRÈS INIT: " + tokenIdx);
            //     System.out.println(x[tokenIdx].toString());
            // }

            // Initialize marginals for the variable being fixed (current token in the CMT)
            double[] marginal = new double[nbVal];
            int[] values = new int[nbVal];
            for (int i = 0; i < nbVal; i++) {
                marginal[i] = (x[tokenIdx].contains(i) ? (double) CMTProbDistribution[i] : 0);
                values[i] = i;
            }

            Constraint oracle = Factory.oracle(x[tokenIdx], values, marginal);
            double oracleWeight = 1.0;
            oracle.setWeight(oracleWeight);
            cp.post(oracle);
            if(tokenIdx == 12){
                System.out.println("Domaine du jeton AVANT BP: " + tokenIdx);
                System.out.println(x[tokenIdx].toString());
            }
            // cp.setTraceBPFlag(true);
            cp.fixPoint();
            cp.vanillaBP(5);
            x[tokenIdx].normalizeMarginals();
            // if(tokenIdx == 12){
            //     System.out.println("Domaine du jeton APRÈS BP: " + tokenIdx);
            //     System.out.println(x[tokenIdx].toString());
            // }

            double[] cpbp_marginals = new double[nbVal];
            
            for (int i = 0; i < nbVal; i++) {
                cpbp_marginals[i] = (x[tokenIdx].contains(i) ? x[tokenIdx].marginal(i) : 0);
            }

            return cpbp_marginals;
        }
        catch (InconsistencyException e) {
            System.err.println("Error 2: " + "Inconsistency Exception");
            e.printStackTrace();
            System.exit(2) ;
            return new double[]{1.0, 0.0, 0.0};
        }
        catch (Exception  e) {
            System.err.println("Error 3: " + e.getMessage());
            e.printStackTrace();
            System.exit(3);
            return new double[]{1.0, 0.0, 0.0};
        }
    }

    public static void redirectStdout() {
        try {
            // Create file in the same directory as this Java file
            // From minicpbp/src/main/java/, go to minicpbp/examples/
            String debugPath = "minicpbp/examples/BP_debug_rhythme.txt";
            // Ensure parent directory exists
            File debugFile = new File(debugPath);
            debugFile.getParentFile().mkdirs();
            PrintStream fileOut = new PrintStream(debugFile);
            System.setOut(fileOut);
        }
        catch(FileNotFoundException e) {
            System.err.println("Error 1: " + e.getMessage()) ;
            System.exit(1) ;
        }
        catch(IOException e) {
            System.err.println("Error creating directory: " + e.getMessage()) ;
            System.exit(1) ;
        }
    }

    public static void initVar(IntVar[] x, int nbVar, int nbVal, int idx, int[] previouslyFixedTokens, float[] CMTProbs){
        // set value of previously fixed vars
        if (idx != 0) {
            x[idx-1].assign(previouslyFixedTokens[idx-1]);
        }

        x[idx].normalizeMarginals();

    }

    public static double[][] readSections(String type) {
        
        double[][] sections = {};

        ObjectMapper objectMapper = new ObjectMapper();
        try {
            // Assuming the JSON file is named "sections_your_title_here.json"
            File file = new File("minicpbp/src/main/java/minicpbp/examples/data/MusicCP/"+type+"_sections.json");
            
            // Use TypeReference to inform Jackson about the Map's structure
            Map<String, double[][]> result = objectMapper.readValue(file, new TypeReference<Map<String, double[][]>>() {});

            sections = result.get("sections");
            
        } catch (IOException e) {
            e.printStackTrace();
        } 
            
        return sections;
    }

}
